/* Chapter 10: the nonlinear spring. Recorded runs from results/nonlinear*.json. */
(function () {
  "use strict";
  var F = Fig.figures, el = Fig.el, sv = Fig.sv, R = window.RESULTS || {};
  function median(v) { v = v.slice().sort(function (a, b) { return a - b; }); var m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; }
  function row(method, seed) { return R.nonlinear.rows.filter(function (r) { return r.method === method && r.seed === seed; })[0]; }
  function sweepRows(method, beta) { return R.nonlinear_sweep.rows.filter(function (r) { return r.method === method && r.beta === beta; }); }

  /* ---- What the cube does to the motion ---- */
  F.duffing = function (body) {
    var N = R.nonlinear, T = N.t, plot = Fig.timePlot({ label: "The stiffening spring and the linear spring with the same start" });
    var lin = plot.path("s-truth"), tru = plot.path("s-curve");
    lin.set(T, N.linear_truth); tru.set(T, N.truth);
    body.appendChild(Fig.legend([["blue", "with the cube, beta = " + N.beta], ["truth", "without it"]]));
    body.appendChild(plot.wrap);
    plot.hover(function (t) { return [["with cube", Fig.at(T, N.truth, t)], ["without", Fig.at(T, N.linear_truth, t)]]; });
  };

  /* ---- Six methods, three seeds to look at, ten in the numbers ---- */
  F.nonlinear = function (body) {
    var N = R.nonlinear, T = N.t, M = [
      ["pinn", "PINN", "The same network, loss and optimiser as the linear spring, with beta x³ added to the residual. Nothing else was changed or retuned."],
      ["shooting", "shooting", "The classical answer: integrate the equation from a guessed start and correct the start until the curve passes through the dots. It is the target."],
      ["pinn_linear", "PINN, cube left out", "The right network told the wrong law. It fits the dots and then follows the linear spring, which is what it was asked to do."],
      ["linear_ls", "linear formula", "The least-squares shortcut from chapter 7. It can only draw linear springs, so the nearest one to the dots is the best it can do."],
      ["plain", "plain net", "No equation at all."]];
    var plot = Fig.timePlot({ label: "One method on the nonlinear spring", h: 350, y: [-2, 2], yt: [-2, -1, 0, 1, 2] }), seed = 0, pick = 0;
    plot.band(0, .3, "DOTS");
    var line = plot.path("s-curve"), truth = plot.path("s-truth"), dots = plot.dots([], [], 5);
    truth.set(T, N.truth);
    var stats = Fig.stats(["this seed", "median of 10 seeds", "worst of 10", "noise floor"]), read = Fig.readout("method"), cur;
    function draw() {
      var m = M[pick], r = row(m[0], seed), all = N.rows.filter(function (q) { return q.method === m[0]; }).map(function (q) { return q.mse; });
      cur = r.curve; line.set(T, cur); dots.set(r.dots.t, r.dots.x);
      var med = N.median_mse[m[0]]; line.setAttribute("class", med > 3e-3 ? "s-bad" : "s-curve");
      stats.set([Fig.sci(r.mse), Fig.sci(med), Fig.sci(Math.max.apply(0, all)), Fig.sci(N.noise_floor)]);
      var extra = r.dense_residual !== undefined ? " Its residual against the true law, measured at 2,000 times, is " + Fig.sci(r.dense_residual) + "." : "";
      read.say("<b>" + m[1] + "</b>. " + m[2] + extra);
    }
    body.appendChild(Fig.choice(M.map(function (m) { return m[1]; }), 0, function (i) { pick = i; draw(); }, "chip"));
    body.appendChild(Fig.choice(["seed 0", "seed 1", "seed 2"], 0, function (i) { seed = i; draw(); }));
    body.appendChild(Fig.legend([["truth", "true motion"], ["blue", "chosen method"], ["dot", "measurements"]]));
    [plot.wrap, stats, read].forEach(function (n) { body.appendChild(n); });
    plot.hover(function (t) { return [["method", Fig.at(T, cur, t)], ["true", Fig.at(T, N.truth, t)]]; }); draw();
  };

  /* ---- How much cube before each method gives up ---- */
  F.sweep = function (body) {
    var S = R.nonlinear_sweep, T = R.nonlinear.t, betas = [], method = "pinn", bi;
    S.rows.forEach(function (r) { if (betas.indexOf(r.beta) < 0) betas.push(r.beta); });
    var plot = Fig.timePlot({ label: "PINN on springs with more and more cube", y: [-2, 2], yt: [-2, -1, 0, 1, 2] });
    var truth = plot.path("s-truth"), lin = plot.path("s-faint"), line = plot.path("s-curve"), cur, tr;
    plot.band(0, .3, "DOTS");
    var stats = Fig.stats(["this PINN", "loss on points / dense", "shooting", "linear formula"]), read = Fig.readout("median of 3 seeds");
    function med(m, b, key) { return median(sweepRows(m, b).map(function (r) { return r[key || "mse"]; })); }
    function show() {
      var b = betas[bi], r = sweepRows(method, b).filter(function (q) { return q.curve; })[0], l = sweepRows("linear_ls", b).filter(function (q) { return q.curve; })[0];
      cur = r.curve; tr = S.truth[String(b.toFixed(1))] || S.truth[String(b)]; truth.set(T, tr); line.set(T, cur); lin.set(T, l.curve);
      var p = med(method, b), sh = med("shooting", b), q = med("linear_ls", b), pl = med(method, b, "physics_loss"), dr = med(method, b, "dense_residual");
      line.setAttribute("class", p > 3e-3 ? "s-bad" : "s-curve");
      stats.set([Fig.sci(p), Fig.sci(pl) + " / " + Fig.sci(dr), Fig.sci(sh), Fig.sci(q)]);
      var say = b === 0 ? "No cube: the linear spring of the earlier chapters, where the linear formula is the best possible method. "
        : q > 10 * sh ? "The linear formula (faint) is " + Math.round(q / sh).toLocaleString("en") + " times worse than shooting. " : "";
      say += p < 3 * sh ? "The PINN is level with shooting." : "<span class='bad'>The PINN is " + Math.round(p / sh).toLocaleString("en") + " times worse than shooting.</span>";
      if (p > 3 * sh && r.data_loss > 1e-2) say += " It doesn't even fit the dots: the equation is so loud that the network settles near zero.";
      else if (p > 3 * sh && dr > 30 * pl) say += " The dense residual is far above the training one: the network breaks the equation between the 60 points.";
      else if (p > 3 * sh) say += " Training and dense residuals agree, so the loss is honest: training simply hasn't got there.";
      read.say(say);
    }
    bi = Math.max(0, betas.indexOf(300));
    body.appendChild(Fig.choice(betas.map(function (b) { return "beta " + b; }), bi, function (i) { bi = i; show(); }, "chip"));
    body.appendChild(Fig.choice(["residual / k", "residual / (k + beta)"], 0, function (i) { method = i ? "pinn_scaled" : "pinn"; show(); }));
    body.appendChild(Fig.legend([["truth", "true motion"], ["blue", "PINN, seed 0"]]));
    [plot.wrap, stats, read].forEach(function (n) { body.appendChild(n); });
    plot.hover(function (t) { return [["PINN", Fig.at(T, cur, t)], ["true", Fig.at(T, tr, t)]]; }); show();
  };

  /* ---- Finding c, k and beta ---- */
  F.findbeta = function (body) {
    var I = R.nonlinear_inverse, rows = I.rows, truth = R.nonlinear.beta, noises = [];
    rows.forEach(function (r) { if (noises.indexOf(r.noise) < 0) noises.push(r.noise); });
    var traced = rows.filter(function (r) { return r.trace; });
    var max = Math.max.apply(0, traced.map(function (r) { return r.trace[r.trace.length - 1][0]; }));
    var xt = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000].filter(function (v) { return v <= max; });
    var pb = Fig.plot({ h: 220, x: [0, max], y: [0, 600], xt: xt, yt: [0, 200, 400, 600], xlabel: "loss evaluations", ylabel: "beta", label: "PINN estimate of beta during training, seed 0" });
    pb.back.appendChild(sv("line", { class: "s-truth", x1: pb.L, x2: pb.R, y1: pb.Y(truth), y2: pb.Y(truth) }));
    pb.back.appendChild(sv("text", { class: "s-text-sm", x: pb.R - 4, y: pb.Y(truth) - 7, "text-anchor": "end", text: "TRUE VALUE " + truth }));
    var lb = pb.path("s-curve");
    /* k against beta: every answer, and the line the dots cannot see along. */
    var pk = Fig.plot({ h: 300, x: [50, 350], y: [0, 600], xt: [50, 100, 150, 200, 250, 300, 350], yt: [0, 200, 400, 600], xlabel: "k found", ylabel: "beta found", label: "Where each search ended, in the k-beta plane" });
    var combo = 225 + I.slope * truth;
    pk.back.appendChild(sv("line", { class: "s-faint", x1: pk.X(50), y1: pk.Y((combo - 50) / I.slope), x2: pk.X(350), y2: pk.Y((combo - 350) / I.slope) }));
    pk.back.appendChild(sv("text", { class: "s-text-sm", x: pk.X(300), y: pk.Y((combo - 300) / I.slope) - 10, "text-anchor": "middle", text: "k + " + I.slope.toFixed(2) + " beta = " + combo.toFixed(0) }));
    pk.over.appendChild(sv("circle", { cx: pk.X(225), cy: pk.Y(truth), r: 7, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5 }));
    var marks = sv("g"); pk.over.appendChild(marks);
    var stats = Fig.stats(["PINN: k, beta (seed 0)", "fit_law: k, beta (seed 0)", "best spread, 1% noise", "correlation"]), read = Fig.readout();
    function show(i) {
      var n = noises[i], rs = rows.filter(function (r) { return r.noise === n; }), tr = traced.filter(function (r) { return r.noise === n; })[0];
      lb.set(tr.trace.map(function (q) { return q[0]; }), tr.trace.map(function (q) { return q[3]; }));
      Fig.clear(marks);
      rs.forEach(function (r) {
        var pinn = r.method === "pinn";
        marks.appendChild(pinn ? sv("circle", { cx: pk.X(r.k), cy: pk.Y(r.beta), r: 5, fill: "var(--blue)", "fill-opacity": .8, stroke: "#fff" })
          : sv("rect", { x: pk.X(r.k) - 4.5, y: pk.Y(r.beta) - 4.5, width: 9, height: 9, fill: "var(--muted)", "fill-opacity": .8, stroke: "#fff" }));
      });
      function at(m) { var r = rs.filter(function (q) { return q.method === m && q.seed === 0; })[0]; return r.k.toFixed(0) + ", " + r.beta.toFixed(0); }
      stats.set([at("pinn"), at("fit_law"), "±" + I.sd.k.toFixed(0) + ", ±" + I.sd.beta.toFixed(0), I.corr_k_beta.toFixed(3)]);
      read.say(n === 0 ? "Perfect dots. The classical fit (grey squares) lands exactly on the truth, so the dots do contain the answer. The PINN (blue) slides along the faint line and stops short. Along that line the curve barely changes, so the loss gives it almost no push."
        : "Noise of " + n + ". Now the classical fit scatters along the same line as the PINN. With this much noise the dots fix one combination of k and beta, and the spread along the line is the data's, not the method's.");
    }
    body.appendChild(Fig.choice(noises.map(function (n) { return "noise " + n; }), 0, show));
    body.appendChild(Fig.legend([["blue", "PINN, 3 seeds (blue dots)"], ["dot", "truth (ringed); classical fit (grey squares)"]]));
    [pk.wrap, pb.wrap, stats, read].forEach(function (x) { body.appendChild(x); }); show(0);
  };
})();
