/* docintel admin UI behaviour. No dependencies. All HTML inserted here is rendered and escaped by
   the server (fragments); this file never builds markup from stored content. */
(function () {
  "use strict";
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const XHR = { "X-Requested-With": "fetch" };
  const esc = (s) => (window.CSS && CSS.escape ? CSS.escape(s) : String(s).replace(/["\\]/g, "\\$&"));

  /* ------------------------------------------------------------------ jobs */
  function pollJob(box) {
    const url = box.dataset.jobUrl;
    if (!url) return;
    let failures = 0;
    const tick = () => {
      fetch(url, { headers: XHR })
        .then((r) => {
          if (r.status === 404) throw new Error("gone");
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        })
        .then((d) => {
          failures = 0;
          box.innerHTML = d.html;
          if (d.state === "running") {
            setTimeout(tick, 1500);
          } else if (d.state === "done" && box.dataset.reload === "1") {
            box.dataset.reload = "";
            setTimeout(() => window.location.reload(), 600);
          }
        })
        .catch((e) => {
          if (e.message === "gone") {
            box.textContent = "This job is no longer known to the server (it was restarted). Check the stored results.";
            return;
          }
          failures += 1;
          if (failures < 20) setTimeout(tick, 3000);
          else box.textContent = "Lost contact with the server while polling this job.";
        });
    };
    tick();
  }

  function initJobs() {
    $$(".jobbox[data-job-url]").forEach(pollJob);
    $$("form.jobform").forEach((form) => {
      form.addEventListener("submit", (ev) => {
        ev.preventDefault();
        const btn = $("button[type=submit]", form);
        const target = document.getElementById(form.dataset.target);
        const box = document.createElement("div");
        box.className = "jobbox";
        box.textContent = form.enctype === "multipart/form-data" ? "Uploading…" : "Starting…";
        if (target.classList.contains("jobbox")) { target.replaceChildren(); target.appendChild(box); } else target.prepend(box);
        if (btn) btn.disabled = true;
        fetch(form.action, { method: "POST", body: new FormData(form), headers: XHR, credentials: "same-origin" })
          .then((r) => (r.ok ? r.json() : r.text().then((t) => { throw new Error(r.status === 403 ? "Request refused (CSRF check). Reload the page and try again." : (t.length < 400 && t.indexOf("<") === -1 ? t : "HTTP " + r.status)); })))
          .then((d) => {
            box.dataset.jobUrl = "/jobs/" + encodeURIComponent(d.job_id);
            if (form.dataset.reload === "1") box.dataset.reload = "1";
            pollJob(box);
          })
          .catch((e) => {
            box.className = "note bad";
            box.textContent = "Could not start: " + e.message;
          })
          .finally(() => { if (btn) btn.disabled = false; });
      });
    });
  }

  /* ------------------------------------------------------------------ readback */
  function initReadback() {
    const btn = $("#readbackbtn");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const out = $("#readbackout");
      out.textContent = "Re-reading the stored bytes and hashing them…";
      btn.disabled = true;
      fetch(btn.dataset.url, { headers: XHR })
        .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.text(); })
        .then((html) => { out.innerHTML = html; })
        .catch((e) => { out.textContent = "Readback request failed: " + e.message; })
        .finally(() => { btn.disabled = false; });
    });
  }

  /* ------------------------------------------------------------------ page viewer */
  const nav = $("#pagenav");
  const slot = $("#pageslot");
  let boxesOn = true;
  try { boxesOn = localStorage.getItem("docintel.boxes") !== "0"; } catch (e) { /* private mode */ }

  function currentPage() {
    const pv = $("#pageview");
    return pv ? parseInt(pv.dataset.page, 10) : 1;
  }
  function lastPage() {
    return nav ? $$(".pn", nav).length : 1;
  }

  function highlightUnit(unitId, on) {
    $$('[data-unit="' + esc(unitId) + '"]', slot).forEach((el) => el.classList.toggle("hl", on));
  }

  function showCell(td) {
    const hl = $("#cellhl");
    if (!hl) return;
    let b = null;
    if (td && td.dataset.bbox) { try { b = JSON.parse(td.dataset.bbox); } catch (e) { b = null; } }
    if (Array.isArray(b) && b.length === 4) {
      hl.setAttribute("x", Math.min(b[0], b[2])); hl.setAttribute("y", Math.min(b[1], b[3]));
      hl.setAttribute("width", Math.abs(b[2] - b[0])); hl.setAttribute("height", Math.abs(b[3] - b[1]));
    } else {
      hl.setAttribute("width", 0); hl.setAttribute("height", 0);
    }
  }

  function focusTargets() {
    if (!slot) return;
    const unit = slot.dataset.highlightUnit, cell = slot.dataset.highlightCell;
    slot.dataset.highlightUnit = ""; slot.dataset.highlightCell = "";
    let target = null;
    if (unit) {
      target = $('article.unit[data-unit="' + esc(unit) + '"]', slot);
      if (target) { highlightUnit(unit, true); target.classList.add("flash"); }
    }
    if (cell) {
      const td = $('[data-cell="' + esc(cell) + '"]', slot);
      if (td) { td.classList.add("cellsel"); showCell(td); slot.dataset.pinnedCell = "1"; target = td; }
    }
    if (target) target.scrollIntoView({ block: "center" });
  }

  function wirePage() {
    const wrap = $(".imgwrap", slot);
    if (wrap) wrap.classList.toggle("nobox", !boxesOn);
    slot.dataset.pinnedCell = "";
    focusTargets();
  }

  function loadPage(n, opts) {
    if (!nav || !slot) return;
    n = Math.max(1, Math.min(lastPage(), n));
    const url = nav.dataset.fragment.replace(/\/0$/, "/" + n);
    const pv = $("#pageview");
    if (pv) pv.classList.add("loading");
    if (opts) { slot.dataset.highlightUnit = opts.unit || ""; slot.dataset.highlightCell = opts.cell || ""; }
    fetch(url, { headers: XHR })
      .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.text(); })
      .then((html) => {
        slot.innerHTML = html;
        $$(".pn.cur", nav).forEach((a) => a.classList.remove("cur"));
        const cur = $('.pn[data-page="' + n + '"]', nav);
        if (cur) { cur.classList.add("cur"); if (!nav.classList.contains("collapsed")) cur.scrollIntoView({ block: "nearest" }); }
        const jump = $("#jump"); if (jump) jump.value = n;
        const q = new URLSearchParams({ doc: nav.dataset.doc, page: n });
        history.replaceState(null, "", nav.dataset.base + "?" + q.toString());
        const pane = $("#docpane");
        if (pane && !(opts && (opts.unit || opts.cell))) pane.scrollTop = 0;
        wirePage();
      })
      .catch((e) => {
        if (pv) pv.classList.remove("loading");
        slot.insertAdjacentText("afterbegin", "Could not load page " + n + ": " + e.message + " ");
      });
  }

  function initViewer() {
    if (!slot) return;
    if (nav) {
      nav.addEventListener("click", (ev) => {
        const a = ev.target.closest("a.pn");
        if (!a || ev.metaKey || ev.ctrlKey) return;
        ev.preventDefault();
        loadPage(parseInt(a.dataset.page, 10));
      });
      const prev = $("#prevpage"), next = $("#nextpage"), jf = $("#jumpform"), tn = $("#togglenav"), tb = $("#toggleboxes");
      if (prev) prev.addEventListener("click", () => loadPage(currentPage() - 1));
      if (next) next.addEventListener("click", () => loadPage(currentPage() + 1));
      if (jf) jf.addEventListener("submit", (ev) => { ev.preventDefault(); const v = parseInt($("#jump").value, 10); if (v) loadPage(v); });
      if (tn) tn.addEventListener("click", () => nav.classList.toggle("collapsed"));
      if (tb) {
        tb.checked = boxesOn;
        tb.addEventListener("change", () => {
          boxesOn = tb.checked;
          try { localStorage.setItem("docintel.boxes", boxesOn ? "1" : "0"); } catch (e) { /* ignore */ }
          const wrap = $(".imgwrap", slot); if (wrap) wrap.classList.toggle("nobox", !boxesOn);
        });
      }
      document.addEventListener("keydown", (ev) => {
        if (ev.altKey || ev.ctrlKey || ev.metaKey) return;
        const t = ev.target;
        if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
        if (ev.key === "ArrowLeft") { ev.preventDefault(); loadPage(currentPage() - 1); }
        if (ev.key === "ArrowRight") { ev.preventDefault(); loadPage(currentPage() + 1); }
      });
      const cur = $(".pn.cur", nav); if (cur) cur.scrollIntoView({ block: "nearest" });
    }

    // box <-> unit linking (delegated, so it survives page swaps)
    slot.addEventListener("mouseover", (ev) => {
      const u = ev.target.closest("[data-unit]");
      if (u) highlightUnit(u.dataset.unit, true);
      const td = ev.target.closest("[data-cell]");
      if (td && !slot.dataset.pinnedCell) showCell(td);
    });
    slot.addEventListener("mouseout", (ev) => {
      const u = ev.target.closest("[data-unit]");
      if (u && !u.contains(ev.relatedTarget)) highlightUnit(u.dataset.unit, false);
      const td = ev.target.closest("[data-cell]");
      if (td && !slot.dataset.pinnedCell) showCell(null);
    });
    slot.addEventListener("click", (ev) => {
      const link = ev.target.closest("a.pagelink");
      if (link && nav && !ev.metaKey && !ev.ctrlKey) {
        ev.preventDefault();
        loadPage(parseInt(link.dataset.page, 10));
        return;
      }
      const rect = ev.target.closest("rect.ub");
      if (rect) {
        const card = $('article.unit[data-unit="' + esc(rect.dataset.unit) + '"]', slot);
        if (card) { card.scrollIntoView({ block: "center", behavior: "smooth" }); card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash"); }
        return;
      }
      const td = ev.target.closest("[data-cell]");
      if (td) {
        $$(".cellsel", slot).forEach((c) => c.classList.remove("cellsel"));
        td.classList.add("cellsel"); slot.dataset.pinnedCell = "1"; showCell(td);
        return;
      }
      const head = ev.target.closest("article.unit > header");
      if (head) {
        const box = $('rect.ub[data-unit="' + esc(head.parentElement.dataset.unit) + '"]', slot);
        const wrap = $(".imgwrap", slot);
        if (box && wrap) { wrap.classList.remove("nobox"); box.classList.add("hl"); setTimeout(() => { box.classList.remove("hl"); wrap.classList.toggle("nobox", !boxesOn); }, 1800); }
      }
    });
    wirePage();
  }

  function initMisc() {
    const tl = $("#toggleleft"), panes = $("#panes");
    if (tl && panes) tl.addEventListener("click", () => { const off = panes.classList.toggle("noleft"); tl.textContent = off ? "show email pane" : "hide email pane"; });
    // close count popovers when clicking elsewhere
    document.addEventListener("click", (ev) => { $$("details.pop[open]").forEach((d) => { if (!d.contains(ev.target)) d.removeAttribute("open"); }); });
    // logical table page: mark the cited cell
    const lt = $("#logicaltable");
    if (lt && lt.dataset.highlightCell) {
      const td = $('[data-cell="' + esc(lt.dataset.highlightCell) + '"]', lt);
      if (td) { td.classList.add("cellsel"); td.scrollIntoView({ block: "center" }); }
    }
  }

  document.addEventListener("DOMContentLoaded", () => { initJobs(); initReadback(); initViewer(); initMisc(); });
})();
