/* Interactive spectral and scalp visualizations from measured server payloads.
   No browser-side synthetic values or model calculations are used. */
(function () {
  "use strict";
  var COLORS = { delta: "#38bdf8", theta: "#2dd4bf", alpha: "#a78bfa", beta: "#fbbf24", gamma: "#fb7185" };

  function node(tag, cls, text) {
    var n = document.createElement(tag); if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text; return n;
  }
  function fmt(v, digits) {
    if (v === null || v === undefined || !isFinite(Number(v))) return "—";
    var x = Number(v); return Math.abs(x) >= 100 ? x.toFixed(1) : x.toFixed(digits === undefined ? 4 : digits);
  }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }

  function Advanced(root, data) {
    this.root = root; this.data = data; this.band = "alpha";
    this.channel = "O1"; this.build(); this.renderAll();
  }

  Advanced.prototype.build = function () {
    var self = this; clear(this.root); this.root.classList.add("advanced-explorer");
    var controls = node("div", "viewer-controls");
    var bandLabel = node("label", "control-group"); bandLabel.appendChild(node("span", "control-label", "Frequency band"));
    this.bandSelect = node("select", "input input-compact");
    (this.data.band_order || Object.keys(this.data.bands)).forEach(function (band) {
      var limits = self.data.bands[band], o = node("option", "", band.charAt(0).toUpperCase() + band.slice(1) + " (" + limits[0] + "–" + limits[1] + " Hz)");
      o.value = band; if (band === self.band) o.selected = true; self.bandSelect.appendChild(o);
    });
    bandLabel.appendChild(this.bandSelect); controls.appendChild(bandLabel);
    var channelLabel = node("label", "control-group"); channelLabel.appendChild(node("span", "control-label", "PSD channel"));
    this.channelSelect = node("select", "input input-compact");
    Object.keys(this.data.psd.channels).forEach(function (ch) { var o = node("option", "", ch); o.value = ch; self.channelSelect.appendChild(o); });
    channelLabel.appendChild(this.channelSelect); controls.appendChild(channelLabel);
    this.root.appendChild(controls);

    var cards = node("div", "metric-cards compact-metrics"); this.globalCards = cards; this.root.appendChild(cards);
    var grid = node("div", "grid grid-2 advanced-grid");
    var brainCard = node("div", "subpanel"); brainCard.appendChild(node("h4", "", "Interactive Scalp Topography"));
    brainCard.appendChild(node("p", "muted small", "Hover an electrode for its measured band power. Positions are from MNE standard_1020."));
    this.brain = node("div", "brain-map"); brainCard.appendChild(this.brain); grid.appendChild(brainCard);
    var psdCard = node("div", "subpanel"); psdCard.appendChild(node("h4", "", "Welch Frequency Spectrum"));
    this.psdCanvas = node("canvas", "analysis-canvas"); psdCard.appendChild(this.psdCanvas); grid.appendChild(psdCard);
    var regionCard = node("div", "subpanel"); regionCard.appendChild(node("h4", "", "Regional Relative Power"));
    this.regionCanvas = node("canvas", "analysis-canvas"); regionCard.appendChild(this.regionCanvas); grid.appendChild(regionCard);
    var hemiCard = node("div", "subpanel"); hemiCard.appendChild(node("h4", "", "Left / Right Comparison"));
    this.hemi = node("div", "hemisphere-panel"); hemiCard.appendChild(this.hemi); grid.appendChild(hemiCard);
    this.root.appendChild(grid);
    this.bandSelect.addEventListener("change", function () { self.band = this.value; self.renderAll(); });
    this.channelSelect.addEventListener("change", function () { self.channel = this.value; self.drawPsd(); });
    window.addEventListener("resize", function () { self.drawPsd(); self.drawRegions(); });
  };

  Advanced.prototype.renderAll = function () {
    this.renderCards(); this.renderBrain(); this.drawPsd(); this.drawRegions(); this.renderHemispheres();
  };

  Advanced.prototype.renderCards = function () {
    clear(this.globalCards);
    var summary = this.data.global[this.band];
    [[this.band.charAt(0).toUpperCase() + this.band.slice(1) + " relative power", (summary.relative_power * 100).toFixed(2) + "%"],
     ["Absolute power", fmt(summary.absolute_power_uv2, 3) + " µV²"],
     ["Alpha asymmetry", fmt(this.data.alpha_asymmetry, 4)],
     ["Epochs", String(this.data.n_epochs)]].forEach(function (item) {
       var c = node("div", "metric"); c.appendChild(node("div", "v", item[1])); c.appendChild(node("div", "k", item[0])); this.globalCards.appendChild(c);
     }, this);
  };

  Advanced.prototype.renderBrain = function () {
    clear(this.brain); var self = this;
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 360 390"); svg.setAttribute("class", "brain-svg");
    function shape(tag, attrs) { var s = document.createElementNS("http://www.w3.org/2000/svg", tag); Object.keys(attrs).forEach(function (k) { s.setAttribute(k, attrs[k]); }); svg.appendChild(s); return s; }
    shape("circle", { cx: 180, cy: 200, r: 145, fill: "#0a1526", stroke: "#41516c", "stroke-width": 3 });
    shape("path", { d: "M165 57 L180 30 L195 57", fill: "none", stroke: "#41516c", "stroke-width": 3 });
    shape("path", { d: "M35 175 Q15 200 35 225 M325 175 Q345 200 325 225", fill: "none", stroke: "#41516c", "stroke-width": 3 });
    var valid = this.data.electrodes.filter(function (e) { return e.position; });
    var values = valid.map(function (e) { return e.relative_power[self.band]; });
    var min = Math.min.apply(Math, values), max = Math.max.apply(Math, values);
    var tooltip = node("div", "brain-tooltip hidden"); this.brain.appendChild(tooltip);
    valid.forEach(function (e) {
      var x = 180 + e.position.plot_x * 142, y = 200 - e.position.plot_y * 142;
      var t = (e.relative_power[self.band] - min) / (max - min + 1e-12);
      var hue = 205 - 170 * t;
      var c = shape("circle", { cx: x, cy: y, r: 17, fill: "hsl(" + hue + ",78%,55%)", stroke: "#e2e8f0", "stroke-width": 1.5, tabindex: 0 });
      var label = shape("text", { x: x, y: y + 4, "text-anchor": "middle", fill: "#07111f", "font-size": 10, "font-weight": 800 }); label.textContent = e.channel;
      function show(event) {
        tooltip.classList.remove("hidden");
        tooltip.innerHTML = "<b>" + e.channel + "</b><br>Relative " + self.band + ": " + (e.relative_power[self.band] * 100).toFixed(2) + "%<br>Absolute: " + fmt(e.absolute_power_uv2[self.band], 3) + " µV²<br>θ/α: " + fmt(e.theta_alpha_ratio, 3);
        var rect = self.brain.getBoundingClientRect(); tooltip.style.left = Math.min(rect.width - 170, Math.max(4, event.clientX - rect.left + 8)) + "px"; tooltip.style.top = Math.max(4, event.clientY - rect.top - 58) + "px";
      }
      c.addEventListener("mousemove", show); label.addEventListener("mousemove", show);
      c.addEventListener("mouseleave", function () { tooltip.classList.add("hidden"); }); label.addEventListener("mouseleave", function () { tooltip.classList.add("hidden"); });
    });
    this.brain.insertBefore(svg, tooltip);
    var legend = node("div", "map-legend"); legend.innerHTML = "<span>Lower measured power</span><i></i><span>Higher measured power</span>"; this.brain.appendChild(legend);
  };

  Advanced.prototype.setupCanvas = function (canvas, height) {
    var width = Math.max(420, canvas.parentElement.clientWidth - 4), dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.style.width = width + "px"; canvas.style.height = height + "px"; canvas.width = width * dpr; canvas.height = height * dpr;
    var ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr); ctx.fillStyle = "#08111f"; ctx.fillRect(0, 0, width, height); return { ctx: ctx, w: width, h: height };
  };

  Advanced.prototype.drawPsd = function () {
    var s = this.setupCanvas(this.psdCanvas, 300), ctx = s.ctx, w = s.w, h = s.h;
    var f = this.data.psd.frequencies_hz, p = this.data.psd.channels[this.channel];
    var left = 48, top = 18, right = 15, bottom = 38, pw = w-left-right, ph = h-top-bottom;
    var logs = p.map(function (v) { return Math.log10(Math.max(v, 1e-12)); });
    var min = Math.min.apply(Math, logs), max = Math.max.apply(Math, logs); if (max-min < .1) max=min+.1;
    var limits = this.data.bands[this.band]; ctx.fillStyle = "rgba(167,139,250,.12)";
    var bx0 = left + (limits[0]/45)*pw, bx1 = left + (limits[1]/45)*pw; ctx.fillRect(bx0, top, bx1-bx0, ph);
    ctx.strokeStyle="#1e2b45"; ctx.fillStyle="#8292ab"; ctx.font="10px Segoe UI";
    for(var g=0;g<=5;g++){var x=left+pw*g/5;ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,top+ph);ctx.stroke();ctx.fillText((45*g/5).toFixed(0)+" Hz",x-10,h-13);}
    ctx.strokeStyle=COLORS[this.band]||"#22d3ee";ctx.lineWidth=1.8;ctx.beginPath();
    f.forEach(function(freq,i){if(freq>45)return;var x=left+freq/45*pw,y=top+(max-logs[i])/(max-min)*ph;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();
    ctx.fillStyle="#dbe6f5";ctx.font="bold 11px Segoe UI";ctx.fillText(this.channel+" · log₁₀ PSD (µV²/Hz)",left,12);
  };

  Advanced.prototype.drawRegions = function () {
    var s=this.setupCanvas(this.regionCanvas,300),ctx=s.ctx,w=s.w,h=s.h,regions=Object.keys(this.data.regional);
    var vals=regions.map(function(r){return this.data.regional[r].relative_power[this.band];},this),max=Math.max.apply(Math,vals)*1.12||1;
    var left=42,top=22,bottom=52,pw=w-left-12,ph=h-top-bottom,bw=pw/regions.length*.58;
    ctx.strokeStyle="#1e2b45";ctx.beginPath();ctx.moveTo(left,top);ctx.lineTo(left,h-bottom);ctx.lineTo(w-12,h-bottom);ctx.stroke();
    regions.forEach(function(r,i){var x=left+(i+.5)*pw/regions.length-bw/2,bh=vals[i]/max*ph;ctx.fillStyle=COLORS[this.band]||"#22d3ee";ctx.fillRect(x,h-bottom-bh,bw,bh);ctx.fillStyle="#cbd5e1";ctx.font="10px Segoe UI";ctx.fillText(r.slice(0,4),x,h-bottom+16);ctx.fillText((vals[i]*100).toFixed(1)+"%",x,h-bottom-bh-5);},this);
  };

  Advanced.prototype.renderHemispheres = function () {
    clear(this.hemi); var h=this.data.hemispheres[this.band];
    var compare=node("div","hemi-compare");
    var left=node("div","hemi-side left");left.appendChild(node("span","muted","Left"));left.appendChild(node("b","",(h.left_relative*100).toFixed(2)+"%"));
    var right=node("div","hemi-side right");right.appendChild(node("span","muted","Right"));right.appendChild(node("b","",(h.right_relative*100).toFixed(2)+"%"));
    compare.appendChild(left);compare.appendChild(right);this.hemi.appendChild(compare);
    var ratios=node("div","ratio-list");
    Object.keys(this.data.regional).forEach(function(r){var item=node("div","ratio-row");item.appendChild(node("span","",r.charAt(0).toUpperCase()+r.slice(1)+" θ/α"));item.appendChild(node("b","mono",fmt(this.data.regional[r].theta_alpha_ratio,3)));ratios.appendChild(item);},this);
    this.hemi.appendChild(ratios);
  };

  window.NeuroAdvanced = { mount: function (id, data) { var root=typeof id==="string"?document.getElementById(id):id;if(!root||!data)return null;return new Advanced(root,data); } };
})();
