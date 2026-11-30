from contextlib import nullcontext
import gc
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

from .study import image_rgb


class Engine:
    def __init__(self, settings, *, preferred_denoiser_cpu_blocks=None):
        self.settings = settings
        self.preferred_denoiser_cpu_blocks = preferred_denoiser_cpu_blocks
        self.active = None
        self.model = None
        self.processor = None
        self.torch = None
        self.denoiser_cpu_blocks = None

    def close(self):
        self.active = self.model = self.processor = None
        self.denoiser_cpu_blocks = None
        if self.torch is not None:
            gc.collect()
            self.torch.cuda.empty_cache()

    def load(self, key):
        if self.active == key:
            return
        self.close()
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("A CUDA device with BF16 support is required.")
        from huggingface_hub import constants, hf_hub_download

        self.torch = torch
        model_key = key.removesuffix("-text")
        model = self.settings["models"][model_key]
        source = model["id"]
        source_kwargs = {"revision": model["revision"]}
        if constants.HF_HUB_OFFLINE:
            manifest = "model_index.json" if model_key in ("flux", "qwen-image") else "config.json"
            cached_manifest = hf_hub_download(
                source, manifest, revision=model["revision"], local_files_only=True,
            )
            source = str(Path(cached_manifest).parent)
            source_kwargs = {"local_files_only": True}
        print(f"Loading {model['id']} at {model['revision'][:10]}", flush=True)
        if model_key in ("flux", "qwen-image"):
            self.model = self.load_image_pipeline(key, source, source_kwargs)
        else:
            from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(source, **source_kwargs)
            qwen_kwargs = {
                **source_kwargs,
                "dtype": torch.bfloat16,
                "attn_implementation": "sdpa",
                "device_map": {"": 0},
            }
            cpu_embeddings = self.settings.get("qwen_cpu_embeddings", False)
            if cpu_embeddings:
                qwen_kwargs["device_map"] = {"": "cpu"}
            elif self.settings["qwen_gpu_gib"] is not None:
                from accelerate.utils import get_max_memory

                qwen_kwargs.update(
                    device_map="auto",
                    max_memory={
                        0: f"{self.settings['qwen_gpu_gib']}GiB",
                        "cpu": get_max_memory()["cpu"],
                    },
                )
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(source, **qwen_kwargs).eval()
            if cpu_embeddings:
                self._keep_input_embeddings_on_cpu()
        self.active = key

    def load_image_pipeline(self, key, source, source_kwargs):
        kwargs = {"torch_dtype": self.torch.bfloat16, **source_kwargs}
        if key in ("flux", "flux-text"):
            from diffusers import Flux2KleinPipeline

            placement = self.settings["flux_placement"]
            if key == "flux-text":
                kwargs.update(vae=None, transformer=None)
                placement = "cuda"
            elif placement == "split-text":
                kwargs.update(text_encoder=None, tokenizer=None)
            pipeline = Flux2KleinPipeline.from_pretrained(source, is_distilled=False, **kwargs)
            if pipeline.config.is_distilled:
                raise ValueError("The FLUX checkpoint must be the undistilled Base model.")
        else:
            from diffusers import QwenImage21Pipeline

            placement = self.settings["qwen_image_placement"]
            if key == "qwen-image-text":
                kwargs.update(vae=None, transformer=None)
                placement = "cuda"
            elif placement == "split-text":
                kwargs.update(text_encoder=None)
            pipeline = QwenImage21Pipeline.from_pretrained(source, **kwargs)
        denoiser_blocks = self.settings.get("denoiser_cpu_blocks", 0)
        text_blocks = self.settings.get("text_encoder_cpu_blocks", 0)
        if key.endswith("-text") and text_blocks:
            encoder = pipeline.text_encoder.model
            language_model = getattr(encoder, "language_model", encoder)
            self.place_pipeline_blocks(pipeline, language_model.layers, text_blocks)
        elif placement == "split-text" and denoiser_blocks:
            preferred = self.preferred_denoiser_cpu_blocks
            free, _ = self.torch.cuda.mem_get_info()
            if preferred is not None:
                minimum = 18_300 if key == "flux" else 17_100
                if free >= minimum * 2**20:
                    denoiser_blocks = preferred
            blocks = pipeline.transformer.transformer_blocks
            if key == "qwen-image" and free < 14 * 2**30:
                denoiser_blocks = max(denoiser_blocks, min(12, len(blocks)))
            decode_blocks = min(4, len(blocks) - denoiser_blocks) if key == "qwen-image" else 0
            self.place_pipeline_blocks(pipeline, blocks, denoiser_blocks, decode_blocks=decode_blocks)
            self.denoiser_cpu_blocks = denoiser_blocks
        elif placement == "cuda":
            pipeline.to("cuda:0")
        elif placement == "sequential":
            pipeline.enable_sequential_cpu_offload()
        else:
            pipeline.enable_model_cpu_offload()
        return pipeline

    def place_pipeline_blocks(self, pipeline, blocks, count, *, decode_blocks=0):
        from accelerate import cpu_offload, cpu_offload_with_hook

        if count > len(blocks):
            raise ValueError(f"Cannot offload {count} blocks from a component with {len(blocks)} blocks.")
        indices = range(len(blocks) - count - decode_blocks, len(blocks))
        selected = [blocks[index] for index in indices]
        device = self.torch.device("cuda:0")
        for index in indices:
            blocks[index] = self.torch.nn.Identity()
        try:
            pipeline.to(device)
        finally:
            for index, block in zip(indices, selected, strict=True):
                blocks[index] = block
        for block in selected[decode_blocks:]:
            cpu_offload(block, execution_device=device, preload_module_classes=[type(block).__name__])
        if decode_blocks:
            hooks = [cpu_offload_with_hook(block, execution_device=device)[1] for block in selected[:decode_blocks]]
            decode = pipeline.vae.decode

            def decode_with_room(*args, **kwargs):
                for hook in hooks:
                    hook.offload()
                self.torch.cuda.empty_cache()
                return decode(*args, **kwargs)

            pipeline.vae.decode = decode_with_room

    def reference_image(self, path):
        size = self.settings["size"]
        return ImageOps.contain(image_rgb(path), (size, size)) if path is not None else None

    def prepare_prompts(self, prompts, *, references=None):
        key = self.settings.get("image_model", "flux")
        requests = (
            ((prompt, None) for prompt in prompts)
            if references is None else zip(prompts, references, strict=True)
        )
        conditions = {}
        for prompt, reference in requests:
            reference = reference if key == "qwen-image" else None
            conditions[prompt, reference] = None
            if self.settings["guidance"] > 1:
                conditions["", reference] = None
        self.load(key + "-text")
        pipeline = self.model
        vectors = {}
        images = {}
        try:
            with self.torch.inference_mode():
                for prompt, reference in conditions:
                    kwargs = {}
                    if reference is not None:
                        if reference not in images:
                            from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

                            image = self.reference_image(reference).convert("RGBA")
                            width, height, _ = calculate_dimensions(self.settings["size"] ** 2, image.width / image.height)
                            images[reference] = pipeline.image_processor.resize(image, width=width, height=height)
                        kwargs["image"] = [images[reference]]
                    encoded = pipeline.encode_prompt(prompt, device="cuda:0", **kwargs)
                    vectors[prompt, reference] = {"prompt_embeds": encoded[0].cpu()}
                    if key == "qwen-image":
                        if encoded[1] is not None:
                            vectors[prompt, reference]["prompt_embeds_mask"] = encoded[1].cpu()
                        if reference is not None:
                            if not encoded[2].any():
                                raise ValueError(f"No image tokens encoded for reference {reference.name}.")
                            vectors[prompt, reference]["image_pad_mask"] = encoded[2].cpu()
        finally:
            del pipeline
            self.close()
        return vectors

    def _keep_input_embeddings_on_cpu(self):
        embedding = self.model.get_input_embeddings()
        output = self.model.get_output_embeddings()
        if output is not None and embedding.weight is output.weight:
            raise ValueError("CPU input embeddings require untied input and output weights.")
        self.model.set_input_embeddings(self.torch.nn.Identity())
        try:
            self.model.to("cuda:0")
        finally:
            self.model.set_input_embeddings(embedding)

        def send_ids_to_cpu(_module, args):
            return (args[0].to("cpu"),)

        def send_embeddings_to_gpu(_module, _args, output):
            return output.to("cuda:0")

        embedding.register_forward_pre_hook(send_ids_to_cpu)
        embedding.register_forward_hook(send_embeddings_to_gpu)

    def measure(self, work):
        torch = self.torch
        if torch is not None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode() if torch is not None else nullcontext():
            value = work()
        if torch is not None:
            torch.cuda.synchronize()
        return value, {
            "seconds": round(time.perf_counter() - start, 4),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch else None,
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1) if torch else None,
        }

    def render(self, spec, reference, prompt_vectors=None):
        size = self.settings["size"]
        if self.settings["backend"] == "mock":
            return self.measure(lambda: mock_image(size, spec["seed"], reference))
        key = self.settings.get("image_model", "flux")
        self.load(key)
        ref = self.reference_image(reference)
        torch = self.torch
        pipeline = self.model
        guidance = self.settings["guidance"]
        sampling = {"guidance_scale": guidance}
        if key == "qwen-image":
            sampling = {"true_cfg_scale": guidance, "output_resolution": size}
            if guidance > 1 and prompt_vectors is None:
                sampling["negative_prompt"] = ""
        masks = {}
        if prompt_vectors is not None:
            condition_ref = reference if key == "qwen-image" else None
            channels = [(spec["prompt"], "")]
            if ("", condition_ref) in prompt_vectors:
                channels.append(("", "negative_"))
            for prompt, prefix in channels:
                values = {name: tensor.to("cuda:0") for name, tensor in prompt_vectors[prompt, condition_ref].items()}
                if "image_pad_mask" in values:
                    masks[id(values["prompt_embeds"])] = values.pop("image_pad_mask")
                sampling.update({prefix + name: value for name, value in values.items()})
        encode_prompt = pipeline.encode_prompt

        def encode_with_mask(**kwargs):
            # QwenImage21Pipeline forwards the embeddings and attention mask, but omits the image-token mask.
            return encode_prompt(image_pad_mask=masks[id(kwargs["prompt_embeds"])], **kwargs)

        with patch.object(pipeline, "encode_prompt", encode_with_mask) if masks else nullcontext():
            image, measurement = self.measure(lambda: pipeline(
                prompt=spec["prompt"] if prompt_vectors is None else None,
                image=ref,
                height=size,
                width=size,
                num_inference_steps=self.settings["steps"],
                num_images_per_prompt=self.settings["batch_size"],
                generator=torch.Generator(device="cuda").manual_seed(spec["seed"]),
                **sampling,
            ).images[0])
        if image.size != (size, size):
            raise ValueError(f"Unexpected {key} output dimensions: {image.size}")
        if self.denoiser_cpu_blocks is not None:
            measurement["denoiser_cpu_blocks"] = self.denoiser_cpu_blocks
        return image, measurement

    def proposal(self, request, reference, check, mock):
        if self.settings["backend"] == "mock":
            value, measurement = self.measure(lambda: check(mock))
            return {**value, "raw_response": json.dumps(mock, ensure_ascii=False)}, measurement
        self.load("qwen")
        content = [{"type": "text", "text": request["instruction"]}]
        image = image_rgb(reference) if reference is not None else None
        if image is not None:
            content.insert(0, {"type": "image", "image": image})
        messages = [{"role": "user", "content": content}]
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        processor = self.processor

        def validated(raw, retain_rules):
            data = parse_json_object(raw)
            if retain_rules and data.get("change") is not False:
                raise ValueError("This retry requires the current rules and change=false.")
            return check(data)

        class CompleteProposal(StoppingCriteria):
            def __init__(self, input_length, retain_rules):
                self.input_length = input_length
                self.retain_rules = retain_rules

            def __call__(self, input_ids, scores, **kwargs):
                if "}" not in processor.tokenizer.decode(input_ids[0, -1:].tolist()):
                    return False
                text = processor.tokenizer.decode(
                    input_ids[0, self.input_length:].tolist(), skip_special_tokens=True,
                )
                try:
                    validated(text, self.retain_rules)
                except (ValueError, KeyError, TypeError):
                    return False
                return True

        def generate():
            feedback = []
            attempts = 8 if request.get("may_transform") else 5
            for attempt in range(attempts):
                current_messages = messages
                retain_rules = attempt >= 5
                if retain_rules:
                    instruction = (
                        "Write one concrete English prompt to edit the supplied artwork. Specify visible changes "
                        "and the resulting composition in at most 60 words. Retain the current premise and every rule. "
                        'Return one JSON object with {"change": false, "rationale": "...", "prompt": "..."}. '
                        "Current premise and rules: " + json.dumps(request["rule_before"], ensure_ascii=False)
                    )
                    current_messages = [{"role": "user", "content": [*content[:-1], {"type": "text", "text": instruction}]}]
                elif feedback:
                    correction = f"The previous draft failed validation: {feedback[-1]} Return a complete corrected JSON object."
                    if request.get("may_transform"):
                        correction += (
                            " For change=true, state a substantively different governing premise and write the new rules. "
                            "If you intend to keep the current premise, use change=false and implement its existing rules."
                        )
                    current_messages = [{"role": "user", "content": [*content, {"type": "text", "text": correction}]}]
                prompt = processor.apply_chat_template(
                    current_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                inputs = processor(text=prompt, images=image, add_special_tokens=False, return_tensors="pt").to("cuda:0")
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                input_length = inputs["input_ids"].shape[1]
                stop = StoppingCriteriaList([CompleteProposal(input_length, retain_rules)])
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(request["seed"] + attempt)
                    output = self.model.generate(
                        **inputs,
                        max_new_tokens=self.settings["qwen_max_new_tokens"],
                        do_sample=True,
                        temperature=self.settings["qwen_temperature"],
                        top_p=self.settings["qwen_top_p"],
                        top_k=self.settings["qwen_top_k"],
                        stopping_criteria=stop,
                    )
                new_tokens = output[:, input_length:]
                raw = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
                try:
                    value = validated(raw, retain_rules)
                    if feedback:
                        value["validation_feedback"] = feedback
                    if retain_rules:
                        value["retained_after_validation"] = True
                    return {**value, "raw_response": raw,
                            "sampling_seed": request["seed"] + attempt, "attempt": attempt + 1}
                except (ValueError, KeyError, TypeError) as error:
                    feedback.append(str(error))
                    print(f"Qwen JSON attempt {attempt + 1}: {error}. "
                          f"Received {new_tokens.shape[1]} tokens starting {raw[:200]!r}.", flush=True)
            raise ValueError(f"Qwen did not return the requested JSON after {attempts} attempts: {feedback[-1]}")

        return self.measure(generate)


def parse_json_object(raw):
    text = re.sub(r"^.*?</think>", "", raw, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    value, _ = json.JSONDecoder().raw_decode(text)
    if not isinstance(value, dict):
        raise ValueError("Expected one JSON object from Qwen.")
    return value


def mock_image(size, seed, reference):
    from random import Random

    rng = Random(seed)
    image = Image.new("RGB", (size, size), (35, 31, 56))
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(size), rng.randrange(size)
        width, height = rng.randrange(4, size // 3), rng.randrange(4, size // 3)
        color = tuple(rng.randrange(40, 224) for _ in range(3))
        draw.rectangle((x, y, x + width, y + height), fill=color)
    if reference is not None:
        ref = ImageOps.pad(image_rgb(reference), (size, size), color=(35, 31, 56))
        image = Image.blend(ref, image, 0.25)
    ImageDraw.Draw(image).text((6, 6), "MOCK", fill="white", stroke_width=1, stroke_fill="black")
    return image
