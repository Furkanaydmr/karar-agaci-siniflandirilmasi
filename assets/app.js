(() => {
  "use strict";

  const DATA = window.PROJECT_DATA;
  if (!DATA) {
    console.error("PROJECT_DATA bulunamadı. assets/model_data.js yüklenmemiş olabilir.");
    return;
  }

  // Türkçe etiket sözlükleri (UI okunabilirliği için)
  const LABELS_TR = {
    job: {
      "admin.": "İdari Personel (admin.)",
      "blue-collar": "Mavi Yaka (blue-collar)",
      entrepreneur: "Girişimci (entrepreneur)",
      housemaid: "Ev Hizmetleri (housemaid)",
      management: "Yönetici (management)",
      retired: "Emekli (retired)",
      "self-employed": "Serbest Meslek (self-employed)",
      services: "Hizmet Sektörü (services)",
      student: "Öğrenci (student)",
      technician: "Teknisyen (technician)",
      unemployed: "İşsiz (unemployed)",
      "Bilinmiyor (NaN)": "Bilinmiyor (NaN)",
    },
    marital: {
      divorced: "Boşanmış",
      married: "Evli",
      single: "Bekar",
    },
    education: {
      illiterate: "Okuryazar Değil (0)",
      "basic.4y": "İlkokul — 4 Yıl (1)",
      "basic.6y": "Ortaokul — 6 Yıl (2)",
      "basic.9y": "Temel Eğitim — 9 Yıl (3)",
      "high.school": "Lise (4)",
      "professional.course": "Meslek Kursu (5)",
      "university.degree": "Üniversite (6)",
    },
    poutcome: {
      success: "Başarılı (success)",
      failure: "Başarısız (failure)",
      nonexistent: "Önceki Yok (nonexistent)",
    },
    contact: {
      cellular: "Cep Telefonu (cellular)",
      telephone: "Sabit Hat (telephone)",
    },
    month: {
      mar: "Mart", apr: "Nisan", may: "Mayıs", jun: "Haziran",
      jul: "Temmuz", aug: "Ağustos", sep: "Eylül", oct: "Ekim",
      nov: "Kasım", dec: "Aralık",
    },
    day_of_week: {
      mon: "Pazartesi", tue: "Salı", wed: "Çarşamba", thu: "Perşembe", fri: "Cuma",
    },
    yesno: {
      yes: "Evet", no: "Hayır",
    },
  };

  const EDA_INSIGHTS = {
    job: "Öğrenciler (%31.4) ve emekliler (%25.3), genel ortalamanın (%11.3) 2–3 katı abonelik oranına ulaşmaktadır; en düşük dönüşüm mavi yaka (%6.9) grubundadır.",
    poutcome: "Önceki pazarlama kampanyasında abone olmuş müşterilerin %65.1'i yeni kampanyada da vadeli mevduat açmıştır — en güçlü davranışsal sinyaldir.",
    contact: "Cep telefonu (cellular, %14.7) üzerinden ulaşılan müşteriler, sabit hat aramalarına (%5.2) kıyasla yaklaşık 3 kat daha yüksek dönüşüm göstermektedir.",
    month: "Mart (%50.5), Aralık (%48.9), Eylül (%44.9) ve Ekim (%43.9) aylarında abonelik oranları zirvededir; en yoğun arama yapılan Mayıs ayında (%6.4) verimlilik en düşüktür.",
  };

  // -------------------------------------------------------------------------
  // 1. Tema Yönetimi & Mobil Menü
  // -------------------------------------------------------------------------
  function initTheme() {
    const root = document.documentElement;
    const saved = localStorage.getItem("dt-theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const initial = saved || (prefersDark ? "dark" : "light");
    root.dataset.theme = initial;

    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const next = root.dataset.theme === "dark" ? "light" : "dark";
        root.dataset.theme = next;
        localStorage.setItem("dt-theme", next);
      });
    }
  }

  function initMobileMenu() {
    const toggle = document.getElementById("menu-toggle");
    const nav = document.getElementById("mobile-nav");
    if (!toggle || !nav) return;

    toggle.addEventListener("click", () => {
      const open = nav.hasAttribute("hidden");
      if (open) {
        nav.removeAttribute("hidden");
        toggle.setAttribute("aria-expanded", "true");
      } else {
        nav.setAttribute("hidden", "");
        toggle.setAttribute("aria-expanded", "false");
      }
    });

    nav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        nav.setAttribute("hidden", "");
        toggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // -------------------------------------------------------------------------
  // 2. Native <dialog> Lightbox (Grafik Büyütme)
  // -------------------------------------------------------------------------
  function initLightbox() {
    const dialog = document.getElementById("lightbox-dialog");
    const img = document.getElementById("lightbox-img");
    const title = document.getElementById("lightbox-title");
    const caption = document.getElementById("lightbox-caption");
    const closeBtn = document.getElementById("lightbox-close");
    if (!dialog) return;

    document.querySelectorAll("[data-lightbox-src]").forEach((trigger) => {
      trigger.addEventListener("click", () => {
        img.src = trigger.getAttribute("data-lightbox-src");
        img.alt = trigger.getAttribute("data-lightbox-title") || "";
        title.textContent = trigger.getAttribute("data-lightbox-title") || "";
        caption.textContent = trigger.getAttribute("data-lightbox-caption") || "";
        if (typeof dialog.showModal === "function") {
          dialog.showModal();
        } else {
          dialog.setAttribute("open", "");
        }
      });
    });

    closeBtn.addEventListener("click", () => dialog.close());
    // Light-dismiss: backdrop tıklanınca kapat
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) {
        dialog.close();
      }
    });
  }

  // -------------------------------------------------------------------------
  // 3. Etkileşimli EDA Dönüşüm Oranı Bar Grafiği
  // -------------------------------------------------------------------------
  function initEdaExplorer() {
    const container = document.getElementById("eda-bar-chart");
    const noteEl = document.getElementById("eda-insight-note");
    const tabs = document.querySelectorAll("[data-eda-tab]");
    if (!container) return;

    function renderTab(key) {
      const items = DATA.eda_rates[key] || [];
      const maxRate = Math.max(...items.map((d) => d.rate), 1);
      const labelMap = LABELS_TR[key] || {};

      container.innerHTML = "";
      items.forEach((item) => {
        const row = document.createElement("div");
        row.className = "bar-row";

        const label = document.createElement("span");
        label.className = "bar-label";
        label.textContent = labelMap[item.label] || item.label;
        label.title = label.textContent;

        const track = document.createElement("div");
        track.className = "bar-track";
        const fill = document.createElement("div");
        fill.className =
          "bar-fill " + (item.rate >= 20 ? "high" : item.rate < 10 ? "low" : "");
        fill.style.width = `${Math.max((item.rate / maxRate) * 100, 2)}%`;
        track.appendChild(fill);

        const meta = document.createElement("span");
        meta.className = "bar-meta";
        meta.innerHTML = `%${item.rate.toFixed(1)} <span>(${item.count.toLocaleString("tr-TR")})</span>`;

        row.append(label, track, meta);
        container.appendChild(row);
      });

      noteEl.textContent = EDA_INSIGHTS[key] || "";
    }

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        tabs.forEach((t) => {
          t.classList.remove("active");
          t.setAttribute("aria-selected", "false");
        });
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");
        renderTab(tab.getAttribute("data-eda-tab"));
      });
    });

    renderTab("job");
  }

  // -------------------------------------------------------------------------
  // 4. Model Karşılaştırma Tablosu ve Özellik Önemi Çubukları
  // -------------------------------------------------------------------------
  function renderModelResults() {
    const tbody = document.getElementById("model-comparison-body");
    if (tbody) {
      tbody.innerHTML = "";
      DATA.summary.modeling.models.forEach((m, idx) => {
        const tr = document.createElement("tr");
        if (idx === 2) tr.className = "selected-row";
        tr.innerHTML = `
          <td>${m.model}</td>
          <td class="num">${m.train_accuracy.toFixed(4)}</td>
          <td class="num">${m.test_accuracy.toFixed(4)}</td>
          <td class="num">${m.train_f1.toFixed(4)}</td>
          <td class="num">${m.test_precision.toFixed(4)}</td>
          <td class="num">${m.test_recall.toFixed(4)}</td>
          <td class="num"><strong>${m.test_f1.toFixed(4)}</strong></td>
          <td class="num">${m.test_roc_auc.toFixed(4)}</td>
          <td class="num">${m.tree_depth}</td>
          <td class="num">${m.n_leaves.toLocaleString("tr-TR")}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    const fiContainer = document.getElementById("feature-importance-bars");
    if (fiContainer) {
      const topFeatures = DATA.summary.modeling.top_features;
      const maxImp = Math.max(...topFeatures.map((f) => f.importance), 0.01);
      fiContainer.innerHTML = "";

      topFeatures.forEach((f) => {
        const row = document.createElement("div");
        row.className = "fi-row";

        const name = document.createElement("span");
        name.className = "fi-name";
        name.textContent = f.feature;
        name.title = f.feature;

        const track = document.createElement("div");
        track.className = "bar-track";
        const fill = document.createElement("div");
        fill.className = "bar-fill high";
        fill.style.width = `${Math.max((f.importance / maxImp) * 100, 1.5)}%`;
        track.appendChild(fill);

        const pct = document.createElement("span");
        pct.className = "fi-pct";
        pct.textContent = `%${(f.importance * 100).toFixed(1)}`;

        row.append(name, track, pct);
        fiContainer.appendChild(row);
      });
    }
  }

  // -------------------------------------------------------------------------
  // 5. Canlı Karar Ağacı Motoru (Scikit-Learn ile %100 Birebir)
  // -------------------------------------------------------------------------
  function encodeFeatures(rawInput) {
    const prep = DATA.preprocessor;
    const vec = [];

    // 1. Sayısal sütunlar: Median Impute + StandardScaler
    for (const col of prep.numeric_cols) {
      const stats = prep.numeric_stats[col];
      let val = rawInput[col];
      if (val === null || val === undefined || val === "" || Number.isNaN(Number(val))) {
        val = stats.median;
      } else {
        val = Number(val);
      }
      vec.push((val - stats.mean) / stats.scale);
    }

    // 2. Sıralı (education): Mode Impute + OrdinalEncoder
    const eduVal = rawInput.education || prep.ordinal_default;
    const eduIdx = prep.education_order.indexOf(eduVal);
    vec.push(eduIdx >= 0 ? eduIdx : -1);

    // 3. Sırasız kategorikler: Mode Impute + OneHotEncoder
    for (const col of prep.nominal_cols) {
      const val = rawInput[col] || prep.nominal_defaults[col];
      const cats = prep.nominal_categories[col];
      for (const cat of cats) {
        vec.push(String(val) === String(cat) ? 1.0 : 0.0);
      }
    }

    return vec;
  }

  function formatConditionHuman(node, rawInput, vec) {
    const prep = DATA.preprocessor;
    const fname = node.feature;

    // Sayısal sütun ise ham ölçekli gerçek eşik göster
    if (Object.prototype.hasOwnProperty.call(prep.numeric_stats, fname)) {
      const stats = prep.numeric_stats[fname];
      let userVal = rawInput[fname];
      if (userVal === null || userVal === undefined || userVal === "" || Number.isNaN(Number(userVal))) {
        userVal = stats.median;
      } else {
        userVal = Number(userVal);
      }
      if (fname === "previously_contacted") {
        return `previously_contacted (${userVal === 1 ? "Evet" : "Hayır"}) <= 0.5`;
      }
      return `${fname} (${Number(userVal).toFixed(2)}) <= ${Number(node.raw_threshold).toFixed(2)}`;
    }

    // Sıralı eğitim düzeyi
    if (fname === "education") {
      const idx = vec[node.feature_idx];
      return `education_seviyesi (${idx}) <= ${node.raw_threshold}`;
    }

    // One-hot kategorik sütun (örn. month_oct <= 0.5)
    const userBin = vec[node.feature_idx];
    return `${fname} (${userBin === 1 ? "Evet=1" : "Hayır=0"}) <= 0.5`;
  }

  function predictWithPath(rawInput) {
    const vec = encodeFeatures(rawInput);
    const nodes = DATA.tree.nodes;
    const path = [];
    let nid = 0;

    while (!nodes[nid].is_leaf) {
      const node = nodes[nid];
      const goLeft = Math.fround(vec[node.feature_idx]) <= node.threshold;
      path.push({
        nodeId: node.id,
        condition: formatConditionHuman(node, rawInput, vec),
        goLeft,
        samples: node.samples,
      });
      nid = goLeft ? node.left : node.right;
    }

    const leaf = nodes[nid];
    return {
      vec,
      pred: leaf.pred,
      probaYes: leaf.proba_yes,
      leaf,
      path,
    };
  }

  function predictForest(vec) {
    const trees = DATA.forest && DATA.forest.trees ? DATA.forest.trees : [];
    if (!trees.length) return null;

    let sumProba = 0;
    let yesVotes = 0;

    for (const nodes of trees) {
      let nid = 0;
      while (nodes[nid][0] !== -1) {
        const [fIdx, thresh, left, right] = nodes[nid];
        nid = Math.fround(vec[fIdx]) <= thresh ? left : right;
      }
      const p = nodes[nid][4];
      sumProba += p;
      if (p >= 0.5) yesVotes += 1;
    }

    const probaYes = sumProba / trees.length;
    return {
      pred: probaYes >= 0.5 ? 1 : 0,
      probaYes,
      yesVotes,
      nTrees: trees.length,
    };
  }

  function initSimulator() {
    const form = document.getElementById("sim-form");
    const presetContainer = document.getElementById("preset-buttons");
    const modeBtns = document.querySelectorAll("[data-sim-mode]");
    const modeNoteEl = document.getElementById("sim-mode-note");
    if (!form || !presetContainer) return;

    let activeMode = DATA.forest ? "forest" : "tree";
    let lastProbaPct = null;
    let lastFormSignature = "";

    const prep = DATA.preprocessor;

    // Select kutularını gerçek kategorilerle doldur
    function populateSelect(id, options, labelDict) {
      const sel = document.getElementById(id);
      if (!sel) return;
      sel.innerHTML = "";
      options.forEach((opt) => {
        const el = document.createElement("option");
        el.value = opt;
        el.textContent = (labelDict && labelDict[opt]) || opt;
        sel.appendChild(el);
      });
    }

    populateSelect("f-job", prep.nominal_categories.job, LABELS_TR.job);
    populateSelect("f-marital", prep.nominal_categories.marital, LABELS_TR.marital);
    populateSelect("f-education", prep.education_order, LABELS_TR.education);
    populateSelect("f-poutcome", prep.nominal_categories.poutcome, LABELS_TR.poutcome);
    populateSelect("f-month", prep.nominal_categories.month, LABELS_TR.month);
    populateSelect("f-day", prep.nominal_categories.day_of_week, LABELS_TR.day_of_week);
    populateSelect("f-housing", prep.nominal_categories.housing, LABELS_TR.yesno);
    populateSelect("f-loan", prep.nominal_categories.loan, LABELS_TR.yesno);
    populateSelect("f-default", prep.nominal_categories.default, LABELS_TR.yesno);

    // Range output senkronizasyonu
    const rangeOutputs = [
      ["f-nr-employed", "out-nr-employed", 1],
      ["f-cons-conf", "out-cons-conf", 1],
      ["f-euribor", "out-euribor", 3],
      ["f-cons-price", "out-cons-price", 3],
    ];

    function syncRangeOutputs() {
      rangeOutputs.forEach(([inputId, outId, digits]) => {
        const inp = document.getElementById(inputId);
        const out = document.getElementById(outId);
        if (inp && out) out.textContent = Number(inp.value).toFixed(digits);
      });
    }

    function readFormValues() {
      const fd = new FormData(form);
      const values = {};
      for (const [key, val] of fd.entries()) {
        values[key] = val === "" ? null : val;
      }
      // previously_contacted == 0 ise pdays boş/medyan olarak gider
      if (Number(values.previously_contacted) === 0) {
        values.pdays = null;
      }
      return values;
    }

    function updatePrediction(resetDelta = false) {
      syncRangeOutputs();
      const raw = readFormValues();
      const sig = JSON.stringify(raw) + "|" + activeMode;
      if (!resetDelta && sig === lastFormSignature) {
        return;
      }
      lastFormSignature = sig;

      const treeRes = predictWithPath(raw);
      const forestRes = activeMode === "forest" ? predictForest(treeRes.vec) : null;
      const activeRes = forestRes || treeRes;
      const pct = activeRes.probaYes * 100;

      // Mode açıklama notu
      if (modeNoteEl) {
        modeNoteEl.textContent =
          activeMode === "forest"
            ? "45 Karar Ağacının ortalama oyu: yaş, meslek, eğitim, kredi dahil tüm alanlara hassas tepki verir."
            : "Resmi ödev modeli (max_depth=5): yalnızca aktif daldaki eşik sınırları geçildiğinde değişir.";
      }

      // Dairesel SVG gösterge (r=74 -> çevre ~464.96)
      const circumference = 2 * Math.PI * 74;
      const fillCircle = document.getElementById("gauge-fill");
      const probaEl = document.getElementById("pred-proba");
      fillCircle.style.strokeDasharray = `${circumference}`;
      fillCircle.style.strokeDashoffset = `${circumference * (1 - activeRes.probaYes)}`;
      fillCircle.style.stroke =
        pct >= 65 ? "var(--success)" : pct >= 45 ? "var(--accent)" : "var(--danger)";
      probaEl.textContent = `%${pct.toFixed(1)}`;

      // Önceki değere göre anlık delta göstergesi
      const deltaEl = document.getElementById("pred-delta");
      if (deltaEl) {
        if (resetDelta || lastProbaPct === null) {
          deltaEl.hidden = true;
        } else {
          const diff = pct - lastProbaPct;
          deltaEl.hidden = false;
          deltaEl.classList.remove("up", "down", "flat");
          if (Math.abs(diff) < 0.05) {
            deltaEl.classList.add("flat");
            deltaEl.textContent = "Değişim: 0.0%";
          } else if (diff > 0) {
            deltaEl.classList.add("up");
            deltaEl.textContent = `▲ +${diff.toFixed(1)}%`;
          } else {
            deltaEl.classList.add("down");
            deltaEl.textContent = `▼ ${diff.toFixed(1)}%`;
          }
        }
      }
      lastProbaPct = pct;

      // Karar bandı
      const verdictEl = document.getElementById("pred-verdict");
      const labelEl = document.getElementById("pred-label");
      const adviceEl = document.getElementById("pred-advice");

      verdictEl.classList.remove("yes", "no");
      if (activeRes.pred === 1) {
        verdictEl.classList.add("yes");
        labelEl.textContent = "Tahmin: ABONE OLUR (Sınıf 1)";
        adviceEl.textContent =
          pct >= 75
            ? "Öncelikli arama listesine alınmalı — çok yüksek dönüşüm potansiyeli."
            : "Hedef kampanya listesine dahil edilmesi önerilir.";
      } else {
        verdictEl.classList.add("no");
        labelEl.textContent = "Tahmin: ABONE OLMAZ (Sınıf 0)";
        adviceEl.textContent =
          "Mevcut makro ve kampanya koşullarında düşük dönüşüm; arama maliyeti optimize edilebilir.";
      }

      // Özet kartları (moda göre)
      const s1Label = document.getElementById("stat-1-label");
      const s2Label = document.getElementById("stat-2-label");
      const s3Label = document.getElementById("stat-3-label");
      const s1Val = document.getElementById("leaf-id");
      const s2Val = document.getElementById("leaf-samples");
      const s3Val = document.getElementById("leaf-entropy");
      const pathHeading = document.getElementById("path-heading");

      if (activeMode === "forest" && forestRes) {
        s1Label.textContent = "Karar Ağacı";
        s2Label.textContent = "Evet Oyu";
        s3Label.textContent = "Test ROC-AUC";
        s1Val.textContent = `${forestRes.nTrees} Ağaç`;
        s2Val.textContent = `${forestRes.yesVotes} / ${forestRes.nTrees}`;
        s3Val.textContent = DATA.forest.test_roc_auc.toFixed(3);
        if (pathHeading) {
          pathHeading.textContent = `Resmi Tekil Ağaç Yolu (%${(treeRes.probaYes * 100).toFixed(1)})`;
        }
      } else {
        s1Label.textContent = "Yaprak Düğüm";
        s2Label.textContent = "Eğitim Örneği";
        s3Label.textContent = "Entropi";
        s1Val.textContent = `#${treeRes.leaf.id}`;
        s2Val.textContent = treeRes.leaf.samples.toLocaleString("tr-TR");
        s3Val.textContent = treeRes.leaf.impurity.toFixed(3);
        if (pathHeading) {
          pathHeading.textContent = "Adım Adım Karar Yolu (Decision Path)";
        }
      }

      // Resmi Tekil Ağaç Karar Yolu listesi
      const pathList = document.getElementById("decision-path-list");
      pathList.innerHTML = "";
      treeRes.path.forEach((step, idx) => {
        const li = document.createElement("li");
        li.innerHTML = `
          <div class="path-step-head">
            <span><strong>Adım ${idx + 1}</strong> (Düğüm #${step.nodeId})</span>
            <span class="path-dir ${step.goLeft ? "true" : "false"}">${step.goLeft ? "EVET → Sol" : "HAYIR → Sağ"}</span>
          </div>
          <span class="path-cond">${step.condition}</span>
        `;
        pathList.appendChild(li);
      });

      const leafLi = document.createElement("li");
      leafLi.className = "path-leaf";
      leafLi.innerHTML = `
        <div class="path-step-head">
          <strong>Tekil Ağaç Yaprağı #${treeRes.leaf.id}</strong>
          <span class="mono">%${(treeRes.probaYes * 100).toFixed(1)} Evet</span>
        </div>
        <span class="muted">${treeRes.leaf.samples.toLocaleString("tr-TR")} eğitim gözlemi • Entropi ${treeRes.leaf.impurity.toFixed(3)}</span>
      `;
      pathList.appendChild(leafLi);
    }

    function applyPreset(preset, activeBtn) {
      presetContainer.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      if (activeBtn) activeBtn.classList.add("active");

      Object.entries(preset.values).forEach(([key, val]) => {
        const input = form.elements.namedItem(key);
        if (!input) return;
        input.value = val === null || val === undefined ? "" : String(val);
      });
      updatePrediction(true);
    }

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-sim-mode");
        if (nextMode === activeMode) return;
        activeMode = nextMode;
        modeBtns.forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        updatePrediction(true);
      });
    });

    // Hazır senaryo butonlarını oluştur
    DATA.presets.forEach((preset, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.innerHTML = `
        <span class="preset-badge">${preset.badge}</span>
        <strong>${preset.title}</strong>
        <span class="preset-desc">${preset.desc}</span>
      `;
      btn.addEventListener("click", () => applyPreset(preset, btn));
      presetContainer.appendChild(btn);
      if (idx === 0) {
        applyPreset(preset, btn);
      }
    });

    form.addEventListener("input", () => {
      presetContainer.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      updatePrediction(false);
    });
    form.addEventListener("change", () => {
      presetContainer.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      updatePrediction(false);
    });
  }

  // Başlat
  initTheme();
  initMobileMenu();
  initLightbox();
  initEdaExplorer();
  renderModelResults();
  initSimulator();
})();
