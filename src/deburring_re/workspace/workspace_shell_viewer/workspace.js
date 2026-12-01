/* 从冻结数据构建Mesh3d外壳；只在切片中显示原始体素能力。 */
"use strict";
const D = WORKSPACE_SHELL_DATA, V = D.voxels, M = D.metadata;
const $ = id => document.getElementById(id);
const workspaceRoot = $("workspaceShellPlot"), sliceRoot = $("sliceCapabilityPlot");
const SIZE = M.source_voxel_size_mm, SHELL_SIZE = D.shell_grid.spacing_mm;
const COLORS = [[0, "#d73027"], [0.5, "#f4c343"], [1, "#169b62"]];
const CAMERA = { eye: { x: 1.55, y: -1.75, z: 1.0 } };
const CONFIG = { responsive: true, displaylogo: false, scrollZoom: true, toImageButtonOptions: { format: "png", width: 1600, height: 1100, scale: 2 } };
const AXES = ["X", "Y", "Z"];
const lookup = new Map(V.voxel_index.map((index, i) => [index.join(","), i]));
const rawSet = new Set(D.shell_grid.raw_flat), closedSet = new Set(D.shell_grid.closed_flat);
const lower = [0, 1, 2].map(axis => Math.min(...V.voxel_index.map(row => row[axis])));
const upper = [0, 1, 2].map(axis => Math.max(...V.voxel_index.map(row => row[axis])));
let selectedIndex = D.initial_voxel, selectedPoint = V.centers_mm[selectedIndex], scheduled = null;
const format = (value, digits = 5) => Number.isFinite(value) ? value.toFixed(digits) : "未知";
const identity = () => [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
function multiply(a, b) { return a.map(row => b[0].map((_, j) => row.reduce((sum, value, k) => sum + value * b[k][j], 0))); }
function rotation(axis, angle) {
    const [x, y, z] = axis, c = Math.cos(angle), s = Math.sin(angle), v = 1 - c;
    return [[c + x * x * v, x * y * v - z * s, x * z * v + y * s, 0], [y * x * v + z * s, c + y * y * v, y * z * v - x * s, 0], [z * x * v - y * s, z * y * v + x * s, c + z * z * v, 0], [0, 0, 0, 1]];
}
function transformPoint(t, mm) { return t.slice(0, 3).map(row => row[0] * mm[0] + row[1] * mm[1] + row[2] * mm[2] + row[3] * 1000); }
function mesh(vertices, faces, options) {
    return { type: "mesh3d", x: vertices.map(v => v[0]), y: vertices.map(v => v[1]), z: vertices.map(v => v[2]), i: faces.map(f => f[0]), j: faces.map(f => f[1]), k: faces.map(f => f[2]), showlegend: false, ...options };
}
function cylinder(a, b, radius, name, color) {
    const direction = b.map((value, j) => value - a[j]), length = Math.hypot(...direction);
    if (length < 0.1) return null;
    const n = direction.map(value => value / length), helper = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let u = cross(n, helper); const norm = Math.hypot(...u); u = u.map(value => value / norm); const v = cross(n, u);
    const vertices = [], faces = [], sides = 18;
    for (const center of [a, b]) for (let i = 0; i < sides; i++) {
        const angle = i / sides * Math.PI * 2;
        vertices.push(center.map((value, j) => value + radius * (Math.cos(angle) * u[j] + Math.sin(angle) * v[j])));
    }
    vertices.push(a, b);
    for (let i = 0; i < sides; i++) {
        const j = (i + 1) % sides;
        faces.push([i, j, i + sides], [j, j + sides, i + sides], [2 * sides, j, i], [2 * sides + 1, i + sides, j + sides]);
    }
    return mesh(vertices, faces, { name, color, opacity: 1, flatshading: false, hoverinfo: "name", lighting: { ambient: 0.65, diffuse: 0.7, roughness: 0.9 } });
}
function robotTraces() {
    const index = selectedIndex === null ? D.initial_voxel : selectedIndex;
    const state = ($("poseKind").value === "worst" ? D.worst_state : D.best_state)[index];
    const q = D.states.q_rad[state]; let t = identity(); const joints = [[0, 0, 0]];
    for (let j = 0; j < 6; j++) {
        t = multiply(multiply(t, D.assets.joint_origins_m[j]), rotation(D.assets.joint_axes[j], q[j]));
        joints.push(transformPoint(t, [0, 0, 0]));
    }
    const traces = [], radii = [82, 68, 58, 48, 40, 34];
    for (let j = 0; j < 6; j++) { const part = cylinder(joints[j], joints[j + 1], radii[j], "简化连杆 " + (j + 1), "#61798d"); if (part) traces.push(part); }
    traces.push({ type: "scatter3d", mode: "markers", name: "实际关节中心", x: joints.slice(1).map(p => p[0]), y: joints.slice(1).map(p => p[1]), z: joints.slice(1).map(p => p[2]), marker: { color: "#475e72", size: 6 }, showlegend: false, hoverinfo: "name" });
    const bend = D.tool.base_to_bend_vector_mm, tip = bend.map((value, j) => value + D.tool.bend_to_tip_vector_mm[j]);
    for (const [a, b, diameter, name] of [[[0, 0, 0], bend, D.tool.base_cylinder_diameter_mm, "新工具第一段"], [bend, tip, D.tool.tip_cylinder_diameter_mm, "新工具第二段"]]) {
        const part = cylinder(transformPoint(t, a), transformPoint(t, b), diameter / 2, name, "#d6a44c"); if (part) traces.push(part);
    }
    const tcp = D.states.tip_mm[state];
    traces.push({ type: "scatter3d", mode: "markers", name: "实际TCP", x: [tcp[0]], y: [tcp[1]], z: [tcp[2]], marker: { color: "#d28a29", size: 5 }, hovertemplate: "实际TCP (%{x:.1f}, %{y:.1f}, %{z:.1f}) mm<extra></extra>", showlegend: false });
    return traces;
}
function baseAxes() {
    const traces = [{ type: "scatter3d", mode: "markers+text", x: [0], y: [0], z: [0], text: ["基座原点"], textposition: "bottom center", marker: { color: "#23384b", size: 5 }, name: "固定基座原点", showlegend: false }];
    for (const [axis, color] of [[0, "#d64d55"], [1, "#29986c"], [2, "#397ec0"]]) {
        const end = [0, 0, 0]; end[axis] = 320;
        traces.push({ type: "scatter3d", mode: "lines+text", name: AXES[axis] + "轴", x: [0, end[0]], y: [0, end[1]], z: [0, end[2]], text: ["", AXES[axis]], textposition: "top center", textfont: { color, size: 15 }, line: { color, width: 6 }, showlegend: false, hoverinfo: "name" });
    }
    return traces;
}
function quadFor(center, axis, position, size) {
    const free = [0, 1, 2].filter(j => j !== axis), half = size / 2;
    return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(sign => { const p = [...center]; p[axis] = position; p[free[0]] += sign[0] * half; p[free[1]] += sign[1] * half; return p; });
}
function sliceTrace(axis, position) {
    const key = $("aggregateMode").value + "_ratio", target = Math.floor(position / SIZE), vertices = [], faces = [], intensity = [], customdata = [];
    for (let index = 0; index < V.centers_mm.length; index++) {
        if (V.voxel_index[index][axis] !== target) continue;
        const offset = vertices.length;
        vertices.push(...quadFor(V.centers_mm[index], axis, position, SIZE));
        faces.push([offset, offset + 1, offset + 2], [offset, offset + 2, offset + 3]);
        intensity.push(V[key][index], V[key][index]);
        for (let j = 0; j < 4; j++) customdata.push([index, V[key][index], V.sample_count[index]]);
    }
    return mesh(vertices, faces, { name: AXES[axis] + "彩色截面", intensity, intensitymode: "cell", cmin: 0, cmax: M.color_green_ratio, colorscale: COLORS, opacity: Number($("sliceOpacity").value), flatshading: true, showscale: false, customdata, hovertemplate: AXES[axis] + "截面 · ρ=%{customdata[1]:.6f}<br>真实采样姿态 %{customdata[2]} 个<extra></extra>", lighting: { ambient: 1, diffuse: 0, specular: 0 } });
}
function addedSlice(axis, position) {
    if ($("shellMode").value !== "closed") return null;
    const target = Math.floor(position / SHELL_SIZE) - D.shell_grid.lower[axis], vertices = [], faces = [];
    for (const cell of D.shell_grid.added_indices) {
        if (cell[axis] !== target) continue;
        const center = cell.map((value, j) => (value + D.shell_grid.lower[j] + 0.5) * SHELL_SIZE), offset = vertices.length;
        vertices.push(...quadFor(center, axis, position + 0.05, SHELL_SIZE)); faces.push([offset, offset + 1, offset + 2], [offset, offset + 2, offset + 3]);
    }
    return mesh(vertices, faces, { name: AXES[axis] + "形态补齐（ρ未知）", color: "#abbcc7", opacity: 0.20, hovertemplate: "局部闭运算补齐 · ρ未知<extra></extra>", lighting: { ambient: 1, diffuse: 0 } });
}
function renderWorkspace() {
    const shell = { ...D.meshes[$("shellMode").value], opacity: Number($("shellOpacity").value) }, traces = [shell];
    if ($("showHigh").checked) traces.push(D.high[$("highThreshold").value].trace);
    const slices = [];
    for (let axis = 0; axis < 3; axis++) {
        const name = AXES[axis], position = Number($("slice" + name).value);
        $("label" + name).textContent = position + " mm";
        if (!$("enable" + name).checked) continue;
        const added = addedSlice(axis, position); if (added) traces.push(added);
        const trace = sliceTrace(axis, position); traces.push(trace); slices.push(name + "=" + position);
    }
    traces.push(...robotTraces(), ...baseAxes());
    if (selectedPoint) traces.push({ type: "scatter3d", mode: "markers", name: "查询位置", x: [selectedPoint[0]], y: [selectedPoint[1]], z: [selectedPoint[2]], marker: { color: "#243b53", size: 6, symbol: "diamond-open", line: { width: 2 } }, hoverinfo: "name", showlegend: false });
    const axisStyle = index => ({ title: { text: "基座 " + AXES[index] + " / mm" }, range: [(lower[index] - 0.7) * SIZE, (upper[index] + 1.7) * SIZE], backgroundcolor: "#f9fbfc", gridcolor: "#e7eef3", zerolinecolor: "#c6d7e1" });
    Plotly.react(workspaceRoot, traces, { margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: "white", scene: { xaxis: axisStyle(0), yaxis: axisStyle(1), zaxis: axisStyle(2), aspectmode: "data", camera: CAMERA }, uirevision: "workspace-shell-fixed-camera" }, CONFIG);
    $("opacityLabel").textContent = Number($("shellOpacity").value).toFixed(2);
    const highNote = $("showHigh").checked ? "；高可操作度命中格 " + D.high[$("highThreshold").value].voxel_count.toLocaleString() : "";
    $("workspaceStatus").textContent = "仅显示空间网格外壳，无密集三维点云；当前截面 " + (slices.join(" / ") || "已关闭") + highNote + "。";
}
function renderSection() {
    const axis = AXES.indexOf($("detailAxis").value), free = [0, 1, 2].filter(j => j !== axis), position = Number($("slice" + AXES[axis]).value), target = Math.floor(position / SIZE), key = $("aggregateMode").value + "_ratio";
    const x = Array.from({ length: upper[free[0]] - lower[free[0]] + 1 }, (_, i) => (i + lower[free[0]] + 0.5) * SIZE);
    const y = Array.from({ length: upper[free[1]] - lower[free[1]] + 1 }, (_, i) => (i + lower[free[1]] + 0.5) * SIZE);
    const z = y.map(() => x.map(() => null)), customdata = y.map(() => x.map(() => [-1, 0]));
    for (let index = 0; index < V.centers_mm.length; index++) if (V.voxel_index[index][axis] === target) {
        const col = V.voxel_index[index][free[0]] - lower[free[0]], row = V.voxel_index[index][free[1]] - lower[free[1]];
        z[row][col] = V[key][index]; customdata[row][col] = [index, V.sample_count[index]];
    }
    Plotly.react(sliceRoot, [{ type: "heatmap", x, y, z, customdata, zmin: 0, zmax: M.color_green_ratio, colorscale: COLORS, hoverongaps: false, colorbar: { title: { text: "ρ" }, len: 0.82, thickness: 12 }, hovertemplate: AXES[free[0]] + "=%{x}, " + AXES[free[1]] + "=%{y} mm<br>ρ=%{z:.6f}<br>实际姿态 %{customdata[1]} 个<extra></extra>" }], { title: { text: AXES[axis] + "=" + position + " mm · 原始 " + SIZE + " mm 体素", font: { size: 13 } }, font: { color: "#536f83", size: 11 }, margin: { l: 60, r: 30, t: 36, b: 46 }, xaxis: { title: { text: AXES[free[0]] + " / mm" }, constrain: "domain" }, yaxis: { title: { text: AXES[free[1]] + " / mm" }, scaleanchor: "x", scaleratio: 1 }, paper_bgcolor: "white", plot_bgcolor: "#f3f6f8", uirevision: "slice-" + axis }, { ...CONFIG, scrollZoom: false });
}
function setMetrics(rows) {
    const root = $("selectedMetrics"); root.replaceChildren();
    for (const [label, value] of rows) { const row = document.createElement("tr"), a = document.createElement("td"), b = document.createElement("td"); a.textContent = label; b.textContent = value; row.append(a, b); root.append(row); }
}
function shellState(point) {
    const cell = point.map((value, j) => Math.floor(value / SHELL_SIZE) - D.shell_grid.lower[j]), shape = D.shell_grid.shape;
    if (cell.some((value, j) => value < 0 || value >= shape[j])) return "外壳网格之外";
    const flat = (cell[0] * shape[1] + cell[1]) * shape[2] + cell[2];
    return rawSet.has(flat) ? "壳体网格有原始样本（局部50mm格未必命中）" : closedSet.has(flat) ? "仅闭运算补齐；无原始ρ" : "未命中 / 空洞；无可达证据";
}
function updateSelection() {
    if (selectedIndex === null) { $("selectionNote").textContent = "查询位置没有原始体素能力数据；不按外壳外观补造ρ。机械臂保留初始真实样本姿态。"; setMetrics([["查询位置 / mm", selectedPoint.map(x => format(x, 1)).join(", ")], ["原始50mm体素", "未命中，ρ未知"], ["壳体状态", shellState(selectedPoint)]]); return; }
    const i = selectedIndex, worst = $("poseKind").value === "worst", state = (worst ? D.worst_state : D.best_state)[i];
    $("selectionNote").textContent = "显示体素中实际" + (worst ? "最差" : "最佳") + "ρ的采样姿态；均值只是一组姿态的统计值。切片平面与实际TCP位置可在同一体素内不同。";
    setMetrics([["体素中心 / mm", V.centers_mm[i].join(", ")], ["实际TCP / mm", D.states.tip_mm[state].map(x => format(x, 1)).join(", ")], ["真实采样姿态数", V.sample_count[i]], ["最佳 ρ", format(V.best_ratio[i], 6)], ["平均 ρ", format(V.mean_ratio[i], 6)], ["最差 ρ", format(V.worst_ratio[i], 6)], ["近奇异姿态占比", format(V.near_singular_fraction[i] * 100, 1) + "%"], ["示例关节角 / deg", D.states.q_rad[state].map(x => format(x * 180 / Math.PI, 1)).join(", ")]]);
}
function selectVoxel(index, moveSlices = false) {
    if (!Number.isInteger(index) || index < 0 || index >= V.centers_mm.length) return;
    selectedIndex = index; selectedPoint = V.centers_mm[index];
    for (let axis = 0; axis < 3; axis++) { $("query" + AXES[axis]).value = selectedPoint[axis]; if (moveSlices) $("slice" + AXES[axis]).value = selectedPoint[axis]; }
    updateSelection(); renderWorkspace(); if (moveSlices) renderSection();
}
function queryPoint(point) {
    if (point.some(value => !Number.isFinite(value))) return;
    const index = lookup.get(point.map(value => Math.floor(value / SIZE)).join(","));
    if (index !== undefined) { selectVoxel(index, true); return; }
    selectedIndex = null; selectedPoint = point; updateSelection(); renderWorkspace();
}
function renderAll() { renderWorkspace(); renderSection(); updateSelection(); }
function card(label, value) { const root = document.createElement("div"), title = document.createElement("span"), number = document.createElement("strong"); root.className = "card"; title.textContent = label; number.textContent = value; root.append(title, number); $("cards").append(root); }
function initialize() {
    card("无自碰撞真实姿态", M.self_collision_free_samples.toLocaleString()); card("原始能力体素", M.source_voxel_count.toLocaleString()); card("壳体网格 / 局部数据", SHELL_SIZE + " / " + SIZE + " mm"); card("局部闭运算补齐", M.morphology.added_cell_count.toLocaleString());
    for (let axis = 0; axis < 3; axis++) {
        const name = AXES[axis], slider = $("slice" + name);
        slider.min = (lower[axis] + 0.5) * SIZE; slider.max = (upper[axis] + 0.5) * SIZE; slider.step = SIZE;
        slider.value = SIZE / 2;
        slider.oninput = () => { $("label" + name).textContent = slider.value + " mm"; clearTimeout(scheduled); scheduled = setTimeout(renderAll, 85); };
        $("enable" + name).onchange = () => { if ($("enable" + name).checked) $("detailAxis").value = name; renderAll(); };
    }
    for (const id of ["shellMode", "showHigh", "highThreshold"]) $(id).onchange = renderWorkspace;
    $("shellOpacity").oninput = () => { $("opacityLabel").textContent = Number($("shellOpacity").value).toFixed(2); Plotly.restyle(workspaceRoot, { opacity: Number($("shellOpacity").value) }, [0]); };
    $("sliceOpacity").oninput = () => { $("sliceOpacityLabel").textContent = Number($("sliceOpacity").value).toFixed(2); clearTimeout(scheduled); scheduled = setTimeout(renderWorkspace, 85); };
    $("aggregateMode").onchange = renderAll; $("detailAxis").onchange = renderSection;
    $("poseKind").onchange = () => { updateSelection(); renderWorkspace(); };
    $("resetCamera").onclick = () => Plotly.relayout(workspaceRoot, { "scene.camera": CAMERA });
    $("exportImage").onclick = () => Plotly.downloadImage(workspaceRoot, { format: "png", width: 1700, height: 1250, scale: 2, filename: "a12_reachability_workspace_shell" });
    $("queryPoint").onclick = () => queryPoint(AXES.map(name => Number($("query" + name).value)));
    $("samplingNote").textContent = M.self_collision_free_samples.toLocaleString() + "个无自碰撞状态及" + M.source_voxel_count.toLocaleString() + "个原始能力体素，未重新采样或计算雅可比";
    $("morphologyNote").textContent = SHELL_SIZE + " mm壳体网格；" + M.morphology.iterations + "层六邻接闭运算；保护大空域与原始≥8格的封闭空洞；不使用凸包和全空洞填充";
    for (let axis = 0; axis < 3; axis++) $("query" + AXES[axis]).value = selectedPoint[axis];
    renderAll();
    workspaceRoot.on("plotly_click", event => { const point = event.points[0]; if (!point) return; const custom = point.customdata; if (Array.isArray(custom) && Number.isInteger(custom[0])) selectVoxel(custom[0]); else if ([point.x, point.y, point.z].every(Number.isFinite)) queryPoint([point.x, point.y, point.z]); });
    sliceRoot.on("plotly_click", event => { const custom = event.points[0]?.customdata; if (Array.isArray(custom) && custom[0] >= 0) selectVoxel(custom[0], true); });
}
initialize();
