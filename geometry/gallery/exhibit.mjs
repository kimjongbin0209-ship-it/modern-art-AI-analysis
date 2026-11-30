const main = document.querySelector("#exhibition");
const tabs = [...document.querySelectorAll("[data-scene]")];
const colors = {
  Human: "#ffd88c", AI: "#8fb2ff", independent: "#8fb2ff",
  recursive: "#ff9c86", transformational: "#76e1c1", initial: "#eff0f3",
};
const labels = {
  independent: "독립 생성", recursive: "재귀 생성", transformational: "변혁 생성",
  fixed: "규칙 고정", "ai-transformed": "AI 변혁", "human-transformed": "인간 변혁",
  initial: "시작 작품", Human: "인간 작품", AI: "AI 생성",
};
const encoders = {dinov2: "DINOv2", siglip2: "SigLIP 2"};
const state = {scene: "space", encoder: "dinov2", movement: "", medium: "", generation: 0, paradigm: "", slot: 1};
const conditions = ["independent", "recursive", "transformational"];
let data;
let threeModule;

function element(name, className, text) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function select(label, options, value, change) {
  const wrap = element("label", "control", label);
  const field = element("select");
  field.setAttribute("aria-label", label);
  for (const [key, name] of options) field.add(new Option(name, key));
  field.value = value;
  field.addEventListener("change", () => change(field.value));
  wrap.append(field);
  return wrap;
}

function sceneHeader(title, status) {
  const row = element("div", "scene-head");
  row.append(element("h2", "", title));
  if (status) row.append(element("p", "status", status));
  main.append(row);
}

function artwork(id, title) {
  const image = element("img", "artwork");
  image.src = "./artworks/" + encodeURIComponent(id) + ".webp";
  image.alt = title;
  image.loading = "lazy";
  return image;
}

function rules(panel, title, item) {
  if (!item) return;
  panel.append(element("h3", "", title), element("p", "", item.premise));
  const list = element("ul", "rule-list");
  for (const rule of item.rules) list.append(element("li", "", rule));
  panel.append(list);
}

function metric(label, value) {
  const item = element("p", "metric", label + " ");
  item.append(element("strong", "", value));
  return item;
}

function legend(keys) {
  const row = element("div", "legend");
  for (const key of keys) {
    const entry = element("span");
    const dot = element("i");
    dot.style.backgroundColor = colors[key];
    entry.append(dot, element("span", "", labels[key]));
    row.append(entry);
  }
  return row;
}

function buildDetail(panel, point) {
  const title = point.label || point.title || point.path + " · " + point.generation + "세대";
  panel.replaceChildren(artwork(point.id, title), element("h3", "", title));
  if (point.artist || point.source) {
    panel.append(element("p", "credit", [point.artist, point.source].filter(Boolean).join(" · ")));
  }
  if (point.movement) panel.append(element("p", "tag", point.movement + " · " + point.medium));
  if (point.condition) panel.append(element("p", "tag", labels[point.condition]));
  if (point.rule_changed) rules(panel, "편집 전 규칙", point.rule_before);
  if (point.rule_after) rules(panel, "이 세대의 규칙", point.rule_after);
  if (point.prompt) panel.append(element("p", "", point.prompt));
}

function projectedFrame(bounds, width, height) {
  const xs = bounds.map(point => point.xy[0]);
  const ys = bounds.map(point => point.xy[1]);
  const [minX, maxX] = [Math.min(...xs), Math.max(...xs)];
  const [minY, maxY] = [Math.min(...ys), Math.max(...ys)];
  const scale = Math.min((width - 48) / Math.max(maxX - minX, .01), (height - 48) / Math.max(maxY - minY, .01));
  return point => [
    width / 2 + (point.xy[0] - (minX + maxX) / 2) * scale,
    height / 2 - (point.xy[1] - (minY + maxY) / 2) * scale,
  ];
}

function drawFlat(canvas, positions, tracks, frame, width, height) {
  const ratio = Math.min(devicePixelRatio, 2);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(ratio, ratio);
  for (const track of tracks) {
    ctx.strokeStyle = colors[track.condition];
    ctx.beginPath();
    for (const point of track.points) ctx.lineTo(...frame(point));
    ctx.stroke();
  }
  for (const mark of positions) {
    ctx.fillStyle = colors[mark.key];
    ctx.beginPath();
    ctx.arc(mark.x, mark.y, 4, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function drawThree(THREE, canvas, positions, tracks, frame, width, height) {
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(width, height, false);
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(0, width, height, 0, .1, 20);
  camera.position.z = 5;
  const dot = new THREE.CircleGeometry(4, 16);
  const dots = new THREE.InstancedMesh(dot, new THREE.MeshBasicMaterial(), positions.length);
  const location = new THREE.Matrix4();
  for (const [index, mark] of positions.entries()) {
    dots.setMatrixAt(index, location.makeTranslation(mark.x, height - mark.y, 1));
    dots.setColorAt(index, new THREE.Color(colors[mark.key]));
  }
  scene.add(dots);
  for (const track of tracks) {
    const vertices = track.points.map(point => {
      const [x, y] = frame(point);
      return new THREE.Vector3(x, height - y, 0);
    });
    const geometry = new THREE.BufferGeometry().setFromPoints(vertices);
    scene.add(new THREE.Line(geometry, new THREE.LineBasicMaterial({color: colors[track.condition]})));
  }
  renderer.render(scene, camera);
  return () => {
    scene.traverse(object => {
      object.geometry?.dispose();
      object.material?.dispose();
    });
    renderer.dispose();
    renderer.forceContextLoss();
  };
}

let plotCleanup = () => {};

function plot(points, bounds, tracks, target = main) {
  if (!points.length) {
    target.append(element("p", "notice", "선택한 필터에 해당하는 작품이 없습니다."));
    return;
  }
  const layout = element("div", "plot-layout");
  const left = element("div");
  const chart = element("div", "plot");
  chart.setAttribute("aria-label", "작품 임베딩의 2차원 UMAP 지도");
  const caption = element("p", "plot-caption", "UMAP · 점을 선택해 작품을 확인하세요.");
  const right = element("div", "panel detail");
  const selection = points.map(point => [point.id, point.label || point.title || (point.path + " · " + labels[point.condition])]);
  const detail = element("div");
  const chartChoice = select("작품", selection, points[0].id, id => renderDetail(id));
  function renderDetail(id) {
    chartChoice.querySelector("select").value = id;
    buildDetail(detail, points.find(point => point.id === id));
  }
  right.append(chartChoice, detail);
  renderDetail(points[0].id);
  left.append(chart, caption);
  layout.append(left, right);
  target.append(layout);
  let positions = [];
  let release = () => {};
  let THREE = null;

  function paint() {
    if (!chart.isConnected) return;
    release();
    release = () => {};
    const width = chart.clientWidth;
    const height = chart.clientHeight;
    const frame = projectedFrame(bounds, width, height);
    positions = points.map(point => {
      const [x, y] = frame(point);
      return {x, y, point, key: point.origin || point.condition || "initial"};
    });
    let canvas = element("canvas");
    canvas.setAttribute("aria-hidden", "true");
    if (THREE) {
      try {
        release = drawThree(THREE, canvas, positions, tracks, frame, width, height);
        chart.replaceChildren(canvas);
        return;
      } catch {
        THREE = null;
        canvas = element("canvas");
        canvas.setAttribute("aria-hidden", "true");
      }
    }
    drawFlat(canvas, positions, tracks, frame, width, height);
    chart.replaceChildren(canvas);
  }

  chart.addEventListener("click", event => {
    const frame = chart.getBoundingClientRect();
    const x = event.clientX - frame.left;
    const y = event.clientY - frame.top;
    let nearest;
    let distance = 14;
    for (const mark of positions) {
      const gap = Math.hypot(mark.x - x, mark.y - y);
      if (gap < distance) {
        nearest = mark;
        distance = gap;
      }
    }
    if (nearest) renderDetail(nearest.point.id);
  });
  const observer = new ResizeObserver(paint);
  observer.observe(chart);
  plotCleanup = () => {
    observer.disconnect();
    release();
  };
  threeModule ||= import("https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js").catch(() => null);
  threeModule.then(module => {
    THREE = module;
    paint();
  });
}

function encoderControl(available) {
  if (!available.includes(state.encoder)) state.encoder = available[0];
  return select("이미지 인코더", available.map(key => [key, encoders[key]]), state.encoder, value => {
    state.encoder = value;
    render();
    main.querySelector(".control select")?.focus();
  });
}

function space() {
  sceneHeader("Space", "인간과 AI 작품의 표현 공간");
  const available = Object.keys(data.space);
  if (!available.length) {
    main.append(element("p", "notice", "실험 1의 이미지 생성과 분석이 완료되면 지도가 표시됩니다."));
    return;
  }
  const controls = element("div", "controls");
  controls.append(encoderControl(available));
  const points = data.space[state.encoder].points;
  for (const [key, label] of [["movement", "사조"], ["medium", "매체"]]) {
    const options = [...new Set(points.map(point => point[key]))].sort().map(value => [value, value]);
    controls.append(select(label, [["", "전체"], ...options], state[key], value => {
      state[key] = value;
      render();
      main.querySelectorAll(".control select")[key === "movement" ? 1 : 2]?.focus();
    }));
  }
  main.append(controls, legend(["Human", "AI"]));
  plot(points.filter(point => (!state.movement || point.movement === state.movement) &&
    (!state.medium || point.medium === state.medium)), points, []);
}

function expansion() {
  sceneHeader("Expansion", "창작 규칙과 결과물");
  if (!data.expansion.length) {
    main.append(element("p", "notice", "실험 2의 선언문과 이미지가 완성되면 여기에 표시됩니다."));
    return;
  }
  const paradigms = [...new Set(data.expansion.map(item => item.title))];
  if (!paradigms.includes(state.paradigm)) state.paradigm = paradigms[0];
  const controls = element("div", "controls");
  controls.append(
    select("초기 패러다임", paradigms.map(title => [title, title]), state.paradigm, value => {
      state.paradigm = value;
      render();
      main.querySelectorAll(".control select")[0]?.focus();
    }),
    select("창작안", [["1", "창작안 1"], ["2", "창작안 2"]], String(state.slot), value => {
      state.slot = Number(value);
      render();
      main.querySelectorAll(".control select")[1]?.focus();
    }),
  );
  main.append(controls);
  const grid = element("div", "expand-grid");
  const proposals = data.expansion.filter(item => item.title === state.paradigm && item.slot === state.slot);
  for (const condition of ["fixed", "ai-transformed", "human-transformed"]) {
    const proposal = proposals.find(item => item.condition === condition);
    const card = element("article", "panel");
    card.append(element("h3", "", labels[condition]));
    if (!proposal) {
      card.append(element("p", "credit", "생성 대기 중"));
    } else {
      const images = element("div", "duo");
      proposal.images.forEach((id, index) => images.append(artwork(id, labels[condition] + " 이미지 " + (index + 1))));
      card.append(images, element("p", "", proposal.concept));
      rules(card, "초기 규칙", proposal.initial);
      rules(card, "적용 규칙", proposal.applied);
      card.append(element("p", "", proposal.rationale));
    }
    grid.append(card);
  }
  main.append(grid);
}

function initialWorks() {
  const baseline = Object.entries(data.baseline);
  if (baseline.length) {
    const values = element("div", "metrics");
    for (const [key, stats] of baseline) values.append(metric(encoders[key] + " D₀", stats.D0.toFixed(4)));
    main.append(values);
  }
  const rows = element("div", "artboard");
  for (const point of data.initial) {
    const card = element("figure", "panel");
    card.append(artwork(point.id, point.title), element("figcaption", "", point.title));
    card.append(element("p", "credit", [point.artist, point.source].filter(Boolean).join(" · ")));
    rows.append(card);
  }
  main.append(rows);
}

function collapse() {
  const available = Object.keys(data.collapse);
  sceneHeader("Collapse", available.length ? "세 조건의 반복 편집 경로" : "세대 0 · 시작 작품 " + data.initial.length + "점");
  if (!available.length) {
    main.append(element("p", "notice", "세대별 편집을 완료하면 생성 경로와 상대적 다양성 Rₜ를 볼 수 있습니다."));
    initialWorks();
    return;
  }
  const controls = element("div", "controls");
  controls.append(encoderControl(available));
  const timeline = element("label", "control timeline");
  const value = element("span");
  const slider = element("input");
  Object.assign(slider, {type: "range", min: 0, max: 8, value: state.generation});
  slider.addEventListener("input", () => {
    state.generation = Number(slider.value);
    drawGeneration();
  });
  timeline.append(value, slider);
  controls.append(timeline);
  const viewport = element("div");
  main.append(controls, legend(["initial", ...conditions]), viewport);
  const {points, metrics} = data.collapse[state.encoder];
  const initials = points.filter(point => point.generation === 0);
  function drawGeneration() {
    plotCleanup();
    viewport.replaceChildren();
    value.textContent = "세대 " + state.generation + " / 8";
    const current = element("div", "metrics");
    for (const row of metrics.filter(row => row.generation === state.generation)) {
      current.append(metric(labels[row.condition] + " Rₜ", row.R_t.toFixed(3)));
    }
    viewport.append(current);
    const tracks = [];
    for (const initial of initials) {
      for (const condition of conditions) {
        const edits = points.filter(point => point.path === initial.path &&
          point.condition === condition && point.generation <= state.generation);
        if (edits.length) tracks.push({condition, points: [initial, ...edits.sort((a, b) => a.generation - b.generation)]});
      }
    }
    plot(points.filter(point => point.generation === state.generation), points, tracks, viewport);
  }
  drawGeneration();
}

function render() {
  plotCleanup();
  plotCleanup = () => {};
  main.replaceChildren();
  tabs.forEach(tab => tab.setAttribute("aria-pressed", String(tab.dataset.scene === state.scene)));
  if (data.backend === "mock") main.append(element("p", "notice", "코드 검증용 모의 데이터"));
  ({space, expansion, collapse})[state.scene]();
}

try {
  const response = await fetch("./data.json");
  if (!response.ok) throw new Error(response.statusText);
  data = await response.json();
  if (!Object.keys(data.space).length && data.initial.length) state.scene = "collapse";
  for (const tab of tabs) {
    tab.addEventListener("click", () => {
      state.scene = tab.dataset.scene;
      render();
    });
  }
  render();
} catch {
  main.replaceChildren(element("p", "notice", "결과 파일을 읽을 수 없습니다. 전시 폴더를 HTTP 서버로 열어 주세요."));
}
