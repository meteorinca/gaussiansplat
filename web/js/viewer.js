/**
 * Wrapper around offline vendored gsplat.js (/static/vendor/gsplat.min.js)
 * with a lightweight WebGL fallback point-splat renderer if gsplat.min.js
 * has not been fetched yet.
 */
export class SplatViewer {
  constructor(canvas, { onLoading } = {}) {
    this.canvas = canvas;
    this.onLoading = onLoading || (() => {});
    this.rafId = null;
    this.mode = null; // "gsplat" | "fallback"
    this.gsplat = null;
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.resizeHandler = null;
    this.fallbackState = null;
  }

  async _tryLoadGsplatLib() {
    if (this.gsplat) return this.gsplat;
    try {
      const mod = await import("/static/vendor/gsplat.min.js");
      this.gsplat = mod;
      return mod;
    } catch {
      return null;
    }
  }

  dispose() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.resizeHandler) {
      window.removeEventListener("resize", this.resizeHandler);
      this.resizeHandler = null;
    }
    if (this.controls && typeof this.controls.dispose === "function") {
      this.controls.dispose();
    }
    if (this.renderer && typeof this.renderer.dispose === "function") {
      this.renderer.dispose();
    }
    if (this.fallbackState && this.fallbackState.cleanup) {
      this.fallbackState.cleanup();
    }
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.controls = null;
    this.fallbackState = null;
    this.mode = null;
  }

  async load(splatUrl) {
    this.dispose();
    this.onLoading(true, "Loading 3D Splat...");

    const SPLAT = await this._tryLoadGsplatLib();
    if (SPLAT && SPLAT.WebGLRenderer && SPLAT.Scene && SPLAT.Loader) {
      await this._loadWithGsplat(SPLAT, splatUrl);
    } else {
      await this._loadWithFallback(splatUrl);
    }
    this.onLoading(false);
  }

  async _loadWithGsplat(SPLAT, splatUrl) {
    this.mode = "gsplat";
    this.scene = new SPLAT.Scene();
    this.camera = new SPLAT.Camera();
    this.renderer = new SPLAT.WebGLRenderer(this.canvas);
    this.controls = new SPLAT.OrbitControls(this.camera, this.canvas);

    this.resizeHandler = () => {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      this.renderer.setSize(Math.max(1, rect.width), Math.max(1, rect.height));
    };
    this.resizeHandler();
    window.addEventListener("resize", this.resizeHandler);

    await SPLAT.Loader.LoadAsync(splatUrl, this.scene, (progress) => {
      const pct = Math.round(progress * 100);
      this.onLoading(true, `Loading 3D Splat (${pct}%)...`);
    });

    const frame = () => {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      this.rafId = requestAnimationFrame(frame);
    };
    this.rafId = requestAnimationFrame(frame);
  }

  async _loadWithFallback(splatUrl) {
    // Minimal built-in WebGL2 orbit renderer for 32-byte .splat files
    // so --mock-gpu and offline preview work even before fetch_upstream.py is run.
    this.mode = "fallback";
    const resp = await fetch(splatUrl);
    if (!resp.ok) throw new Error(`Failed to fetch splat (${resp.status})`);
    const buffer = await resp.arrayBuffer();
    const count = Math.floor(buffer.byteLength / 32);

    const view = new DataView(buffer);
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      const off = i * 32;
      positions[i * 3 + 0] = view.getFloat32(off + 0, true);
      positions[i * 3 + 1] = view.getFloat32(off + 4, true);
      positions[i * 3 + 2] = view.getFloat32(off + 8, true);
      colors[i * 4 + 0] = view.getUint8(off + 24) / 255;
      colors[i * 4 + 1] = view.getUint8(off + 25) / 255;
      colors[i * 4 + 2] = view.getUint8(off + 26) / 255;
      colors[i * 4 + 3] = view.getUint8(off + 27) / 255;
    }

    const gl = this.canvas.getContext("webgl2") || this.canvas.getContext("webgl");
    if (!gl) {
      throw new Error("WebGL is not supported in this browser.");
    }

    const vsSrc = `
      attribute vec3 a_pos;
      attribute vec4 a_col;
      uniform mat4 u_mvp;
      uniform float u_pointSize;
      varying vec4 v_col;
      void main() {
        gl_Position = u_mvp * vec4(a_pos, 1.0);
        gl_PointSize = clamp(u_pointSize / max(0.3, gl_Position.w), 2.0, 24.0);
        v_col = a_col;
      }
    `;
    const fsSrc = `
      precision mediump float;
      varying vec4 v_col;
      void main() {
        vec2 c = gl_PointCoord - vec2(0.5);
        float r2 = dot(c, c);
        if (r2 > 0.25) discard;
        float alpha = v_col.a * exp(-r2 * 10.0);
        gl_FragColor = vec4(v_col.rgb, alpha);
      }
    `;

    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

    const colBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
    const aCol = gl.getAttribLocation(prog, "a_col");
    gl.enableVertexAttribArray(aCol);
    gl.vertexAttribPointer(aCol, 4, gl.FLOAT, false, 0, 0);

    const uMvp = gl.getUniformLocation(prog, "u_mvp");
    const uPointSize = gl.getUniformLocation(prog, "u_pointSize");

    const state = {
      yaw: 0.6,
      pitch: 0.35,
      dist: 4.2,
      dragging: false,
      lastX: 0,
      lastY: 0,
    };

    const onDown = (e) => {
      state.dragging = true;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
    };
    const onMove = (e) => {
      if (!state.dragging) return;
      state.yaw += (e.clientX - state.lastX) * 0.008;
      state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + (e.clientY - state.lastY) * 0.008));
      state.lastX = e.clientX;
      state.lastY = e.clientY;
    };
    const onUp = () => { state.dragging = false; };
    const onWheel = (e) => {
      e.preventDefault();
      state.dist = Math.max(0.8, Math.min(25, state.dist * (1 + e.deltaY * 0.001)));
    };

    this.canvas.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    this.canvas.addEventListener("wheel", onWheel, { passive: false });

    this.resizeHandler = () => {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      this.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      this.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    };
    this.resizeHandler();
    window.addEventListener("resize", this.resizeHandler);

    this.fallbackState = {
      state,
      cleanup: () => {
        this.canvas.removeEventListener("pointerdown", onDown);
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        this.canvas.removeEventListener("wheel", onWheel);
      },
    };

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0.02, 0.025, 0.035, 1.0);

    const frame = () => {
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const aspect = this.canvas.width / Math.max(1, this.canvas.height);
      const mvp = buildOrbitMvp(state.yaw, state.pitch, state.dist, aspect);
      gl.uniformMatrix4fv(uMvp, false, mvp);
      gl.uniform1f(uPointSize, 32.0);
      gl.drawArrays(gl.POINTS, 0, count);
      this.rafId = requestAnimationFrame(frame);
    };
    this.rafId = requestAnimationFrame(frame);
  }

  resetView() {
    if (this.mode === "gsplat" && this.gsplat && this.controls && this.camera) {
      this.camera.position = new this.gsplat.Vector3(0, 0, -5);
      this.controls.setCameraTarget(new this.gsplat.Vector3(0, 0, 0));
    } else if (this.mode === "fallback" && this.fallbackState) {
      this.fallbackState.state.yaw = 0.6;
      this.fallbackState.state.pitch = 0.35;
      this.fallbackState.state.dist = 4.2;
    }
  }
}

function buildOrbitMvp(yaw, pitch, dist, aspect) {
  const fov = (50 * Math.PI) / 180;
  const f = 1.0 / Math.tan(fov / 2);
  const near = 0.1;
  const far = 100.0;
  const proj = new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);

  const cx = dist * Math.cos(pitch) * Math.sin(yaw);
  const cy = dist * Math.sin(pitch);
  const cz = dist * Math.cos(pitch) * Math.cos(yaw);

  const z = normalize([cx, cy, cz]);
  const x = normalize(cross([0, 1, 0], z));
  const y = cross(z, x);

  const view = new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, [cx, cy, cz]), -dot(y, [cx, cy, cz]), -dot(z, [cx, cy, cz]), 1,
  ]);
  return mulMat4(proj, view);
}

function normalize(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}
function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function mulMat4(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}
