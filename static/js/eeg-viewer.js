/* Interactive, dependency-free EEG waveform viewer.
   Rendering uses the actual server-provided samples. The payload is decimated
   for browser display only; scientific analysis remains full resolution. */
(function () {
  "use strict";

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function Viewer(root, payload) {
    this.root = root;
    this.data = payload;
    this.source = "preprocessed_uv";
    this.start = 0;
    this.window = Math.min(10, Math.max(1, payload.duration_sec || 10));
    this.enabled = payload.channels.map(function () { return true; });
    this.drag = null;
    this.build();
    this.draw();
  }

  Viewer.prototype.build = function () {
    var self = this;
    this.root.innerHTML = "";
    this.root.classList.add("eeg-viewer");

    var controls = el("div", "viewer-controls");
    var sourceLabel = el("label", "control-group");
    sourceLabel.appendChild(el("span", "control-label", "Signal"));
    this.sourceSelect = el("select", "input input-compact");
    [["original_uv", "Original mapped"], ["preprocessed_uv", "Preprocessed 0.5–45 Hz"]]
      .forEach(function (item) {
        var option = el("option", "", item[1]); option.value = item[0];
        if (item[0] === self.source) option.selected = true;
        self.sourceSelect.appendChild(option);
      });
    sourceLabel.appendChild(this.sourceSelect); controls.appendChild(sourceLabel);

    var windowLabel = el("label", "control-group");
    windowLabel.appendChild(el("span", "control-label", "Window"));
    this.windowSelect = el("select", "input input-compact");
    [2, 5, 10, 20, 30, 60].forEach(function (seconds) {
      if (seconds <= self.data.duration_sec + .01) {
        var option = el("option", "", seconds + " s"); option.value = seconds;
        if (seconds === self.window) option.selected = true;
        self.windowSelect.appendChild(option);
      }
    });
    windowLabel.appendChild(this.windowSelect); controls.appendChild(windowLabel);

    var zoomIn = el("button", "btn btn-ghost btn-small", "Zoom in");
    var zoomOut = el("button", "btn btn-ghost btn-small", "Zoom out");
    var reset = el("button", "btn btn-ghost btn-small", "Reset");
    var download = el("button", "btn btn-ghost btn-small", "Download PNG");
    controls.appendChild(zoomIn); controls.appendChild(zoomOut);
    controls.appendChild(reset); controls.appendChild(download);
    this.root.appendChild(controls);

    var timeline = el("div", "viewer-timeline");
    this.range = el("input", "viewer-range");
    this.range.type = "range"; this.range.min = 0; this.range.step = .1;
    this.range.max = Math.max(0, this.data.duration_sec - this.window);
    this.range.value = this.start;
    this.timeText = el("span", "mono muted", "");
    timeline.appendChild(this.range); timeline.appendChild(this.timeText);
    this.root.appendChild(timeline);

    var channelBox = el("div", "channel-toggles");
    this.data.channels.forEach(function (name, i) {
      var label = el("label", "channel-toggle");
      var input = el("input"); input.type = "checkbox"; input.checked = true;
      input.addEventListener("change", function () { self.enabled[i] = input.checked; self.draw(); });
      label.appendChild(input); label.appendChild(document.createTextNode(" " + name));
      channelBox.appendChild(label);
    });
    this.root.appendChild(channelBox);

    var frame = el("div", "viewer-canvas-wrap");
    this.canvas = el("canvas", "viewer-canvas");
    this.canvas.setAttribute("aria-label", "Interactive EEG waveform");
    frame.appendChild(this.canvas); this.root.appendChild(frame);
    this.sourceSelect.addEventListener("change", function () { self.source = this.value; self.draw(); });
    this.windowSelect.addEventListener("change", function () {
      self.window = Number(this.value); self.clamp(); self.sync(); self.draw();
    });
    this.range.addEventListener("input", function () { self.start = Number(this.value); self.draw(); });
    zoomIn.addEventListener("click", function () { self.zoom(.5); });
    zoomOut.addEventListener("click", function () { self.zoom(2); });
    reset.addEventListener("click", function () { self.start = 0; self.window = Math.min(10, self.data.duration_sec); self.sync(); self.draw(); });
    download.addEventListener("click", function () {
      var a = document.createElement("a"); a.download = "NeuroDetect_EEG_view.png";
      a.href = self.canvas.toDataURL("image/png"); a.click();
    });

    this.canvas.addEventListener("wheel", function (event) {
      // Preserve normal page scrolling over the large canvas. Ctrl+wheel is an
      // explicit zoom gesture; buttons remain available for every device.
      if (!event.ctrlKey) return;
      event.preventDefault(); self.zoom(event.deltaY < 0 ? .8 : 1.25, event.offsetX / self.canvas.clientWidth);
    }, { passive: false });
    this.canvas.addEventListener("pointerdown", function (event) {
      self.drag = { x: event.clientX, start: self.start }; self.canvas.setPointerCapture(event.pointerId);
    });
    this.canvas.addEventListener("pointermove", function (event) {
      if (!self.drag) return;
      var fraction = (event.clientX - self.drag.x) / Math.max(1, self.canvas.clientWidth);
      self.start = self.drag.start - fraction * self.window; self.clamp(); self.sync(); self.draw();
    });
    this.canvas.addEventListener("pointerup", function () { self.drag = null; });
    window.addEventListener("resize", function () { self.draw(); });
  };

  Viewer.prototype.clamp = function () {
    this.window = Math.max(.5, Math.min(this.window, this.data.duration_sec));
    this.start = Math.max(0, Math.min(this.start, this.data.duration_sec - this.window));
  };

  Viewer.prototype.sync = function () {
    this.range.max = Math.max(0, this.data.duration_sec - this.window);
    this.range.value = this.start;
    var option = Array.prototype.find.call(this.windowSelect.options, function (o) { return Number(o.value) === this.window; }, this);
    if (option) this.windowSelect.value = String(this.window);
  };

  Viewer.prototype.zoom = function (factor, anchor) {
    anchor = anchor === undefined ? .5 : Math.max(0, Math.min(1, anchor));
    var point = this.start + anchor * this.window;
    this.window *= factor;
    this.window = Math.max(.5, Math.min(this.window, this.data.duration_sec));
    this.start = point - anchor * this.window;
    this.clamp(); this.sync(); this.draw();
  };

  Viewer.prototype.draw = function () {
    var canvas = this.canvas;
    var width = Math.max(640, canvas.parentElement ? canvas.parentElement.clientWidth : 640);
    var selected = this.enabled.reduce(function (out, on, i) { if (on) out.push(i); return out; }, []);
    var height = Math.max(300, 48 * Math.max(1, selected.length) + 62);
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.style.width = width + "px"; canvas.style.height = height + "px";
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    var ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr);
    ctx.fillStyle = "#08111f"; ctx.fillRect(0, 0, width, height);
    var left = 58, right = 18, top = 20, bottom = 36;
    var plotW = width - left - right, plotH = height - top - bottom;
    var end = this.start + this.window;
    this.timeText.textContent = this.start.toFixed(1) + "–" + end.toFixed(1) + " s · " + selected.length + " channels";

    ctx.strokeStyle = "#16233b"; ctx.lineWidth = 1; ctx.fillStyle = "#8292ab"; ctx.font = "11px Segoe UI";
    for (var g = 0; g <= 5; g++) {
      var gx = left + plotW * g / 5;
      ctx.beginPath(); ctx.moveTo(gx, top); ctx.lineTo(gx, top + plotH); ctx.stroke();
      var label = (this.start + this.window * g / 5).toFixed(1) + "s";
      ctx.fillText(label, gx - 10, height - 12);
    }
    if (!selected.length) {
      ctx.fillStyle = "#94a3b8"; ctx.font = "15px Segoe UI"; ctx.fillText("Select at least one channel.", left, top + 30); return;
    }
    var times = this.data.time_sec;
    var indexes = [];
    for (var i = 0; i < times.length; i++) if (times[i] >= this.start && times[i] <= end) indexes.push(i);
    if (indexes.length < 2) return;
    var source = this.data[this.source];
    var maxAbs = 1;
    selected.forEach(function (ch) {
      indexes.forEach(function (idx) { var v = Math.abs(source[ch][idx]); if (isFinite(v)) maxAbs = Math.max(maxAbs, v); });
    });
    var rowH = plotH / selected.length;
    var scale = rowH * .38 / maxAbs;
    var palette = ["#22d3ee", "#2dd4bf", "#a78bfa", "#f472b6", "#38bdf8", "#34d399", "#fbbf24", "#fb7185", "#60a5fa", "#c084fc", "#5eead4"];
    selected.forEach(function (ch, row) {
      var y0 = top + rowH * (row + .5);
      ctx.strokeStyle = "#14233a"; ctx.beginPath(); ctx.moveTo(left, y0); ctx.lineTo(left + plotW, y0); ctx.stroke();
      ctx.fillStyle = palette[ch % palette.length]; ctx.font = "bold 11px Segoe UI"; ctx.fillText(this.data.channels[ch], 8, y0 + 4);
      ctx.strokeStyle = palette[ch % palette.length]; ctx.lineWidth = 1; ctx.beginPath();
      indexes.forEach(function (idx, j) {
        var x = left + (times[idx] - this.start) / this.window * plotW;
        var y = y0 - source[ch][idx] * scale;
        if (j === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }, this);
      ctx.stroke();
    }, this);
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px Segoe UI";
    ctx.fillText("shared display scale: ±" + maxAbs.toFixed(1) + " µV", left, 12);
  };

  window.NeuroEEGViewer = {
    mount: function (id, payload) {
      var root = typeof id === "string" ? document.getElementById(id) : id;
      if (!root || !payload) return null;
      return new Viewer(root, payload);
    }
  };
})();
