document.addEventListener('DOMContentLoaded', () => {
  let currentFilter = 'all';
  let currentCategory = 'all';
  let searchQuery = '';
  let selectedQid = null;
  let questionsData = [];

  // DOM Elements
  const tabFailed = document.getElementById('tabFailed');
  const tabPassed = document.getElementById('tabPassed');
  const tabLong = document.getElementById('tabLong');
  const tabAll = document.getElementById('tabAll');
  const searchInput = document.getElementById('searchInput');
  const datasetSelect = document.getElementById('datasetSelect');
  const categorySelect = document.getElementById('categorySelect');
  const questionList = document.getElementById('questionList');
  const emptyState = document.getElementById('emptyState');
  const detailContainer = document.getElementById('detailContainer');
  const btnLiveTest = document.getElementById('btnLiveTest');

  // Metrics elements
  const metricTotal = document.getElementById('metricTotal');
  const metricPassed = document.getElementById('metricPassed');
  const metricFailed = document.getElementById('metricFailed');
  const metricCombined = document.getElementById('metricCombined');
  const metricComp = document.getElementById('metricComp');
  const metricRecall = document.getElementById('metricRecall');
  const metricExtra = document.getElementById('metricExtra');

  // Load Overview Metrics
  async function loadOverview() {
    try {
      const res = await fetch('/api/overview');
      const data = await res.json();
      metricTotal.textContent = data.total_evaluated;
      metricPassed.textContent = `${data.passed} (${data.avg_correctness}%)`;
      metricFailed.textContent = data.failed;
      if (metricCombined) {
        metricCombined.textContent = `${data.avg_combined != null ? data.avg_combined : '--'}%`;
      }
      metricComp.textContent = `${data.avg_completeness}%`;
      metricRecall.textContent = `${data.doc_recall}% (${data.doc_recall_raw != null ? data.doc_recall_raw + '% raw' : ''})`;
      metricExtra.textContent = data.avg_invalid_extra_docs;
    } catch (err) {
      console.error('Failed to load overview:', err);
    }
  }

  // Load Questions List
  async function loadQuestions() {
    questionList.innerHTML = `
      <div class="loading-state">
        <div class="spinner"></div>
        <span>Loading questions...</span>
      </div>
    `;

    try {
      const url = `/api/questions?filter_status=${currentFilter}&category=${currentCategory}&search=${encodeURIComponent(searchQuery)}`;
      const res = await fetch(url);
      const data = await res.json();
      questionsData = data.questions;

      if (!questionsData || questionsData.length === 0) {
        questionList.innerHTML = `<div class="loading-state">No questions found matching criteria.</div>`;
        return;
      }

      questionList.innerHTML = '';
      questionsData.forEach(q => {
        const item = document.createElement('div');
        item.className = `question-item ${q.question_id === selectedQid ? 'selected' : ''}`;
        item.onclick = () => selectQuestion(q.question_id);

        const statusClass = q.is_passed ? 'pass' : 'fail';
        const statusText = q.is_passed ? 'PASS' : 'FAIL';

        const lenTag = currentFilter === 'long'
          ? `${q.word_count}w · ${q.sentence_count}s`
          : `Comp: ${q.completeness}%`;

        item.innerHTML = `
          <div class="q-header-row">
            <div class="q-meta-left">
              <span class="q-id-tag">${q.question_id}</span>
              <span class="q-status-tag ${statusClass}">${statusText}</span>
            </div>
            <span class="q-score-tag">${lenTag}</span>
          </div>
          <div class="q-text-snippet">${q.question}</div>
        `;
        questionList.appendChild(item);
      });

      // Auto-select first if none selected
      if (!selectedQid && questionsData.length > 0) {
        selectQuestion(questionsData[0].question_id);
      }
    } catch (err) {
      questionList.innerHTML = `<div class="loading-state" style="color:var(--danger)">Error loading questions.</div>`;
    }
  }

  // Select Question Detail
  async function selectQuestion(qid) {
    selectedQid = qid;

    // Update sidebar selection
    document.querySelectorAll('.question-item').forEach(el => {
      el.classList.remove('selected');
      if (el.querySelector('.q-id-tag') && el.querySelector('.q-id-tag').textContent === qid) {
        el.classList.add('selected');
      }
    });

    emptyState.style.display = 'none';
    detailContainer.style.display = 'flex';

    try {
      const res = await fetch(`/api/question/${qid}`);
      const data = await res.json();

      document.getElementById('detailQid').textContent = data.question_id;
      document.getElementById('detailCategory').textContent = data.question_type;
      
      const statusBadge = document.getElementById('detailStatus');
      if (data.eval_results.is_passed) {
        statusBadge.className = 'badge status-badge pass';
        statusBadge.textContent = 'PASSED';
      } else {
        statusBadge.className = 'badge status-badge fail';
        statusBadge.textContent = 'FAILED';
      }

      // Sources
      const sourcesBox = document.getElementById('detailSources');
      sourcesBox.innerHTML = '';
      (data.source_types || []).forEach(s => {
        const span = document.createElement('span');
        span.className = 'source-pill';
        span.textContent = s;
        sourcesBox.appendChild(span);
      });

      document.getElementById('detailQuestion').textContent = data.question || '';

      // Score pills with safe guards
      const evalRes = data.eval_results || {};
      document.getElementById('scoreCorrectness').textContent = evalRes.correctness != null ? Number(evalRes.correctness).toFixed(1) : '0.0';
      document.getElementById('scoreCompleteness').textContent = `${evalRes.completeness_pct != null ? evalRes.completeness_pct : 0}%`;
      document.getElementById('scoreRecall').textContent = evalRes.doc_recall === 1.0 || evalRes.doc_recall === true ? 'YES (Recalled)' : (evalRes.doc_recall === 0.0 || evalRes.doc_recall === false ? 'NO (Missed)' : 'N/A');
      document.getElementById('scoreExtraDocs').textContent = evalRes.invalid_extra_docs != null ? evalRes.invalid_extra_docs : 0;

      // Answers
      const rawCand = data.candidate_answer || '(No candidate answer generated)';
      document.getElementById('detailCandidateAnswer').textContent = rawCand;
      document.getElementById('detailGoldAnswer').textContent = data.gold_answer || '(No gold answer provided)';

      // Facts
      const factsList = document.getElementById('factsList');
      factsList.innerHTML = '';
      const facts = data.fact_breakdown || [];
      const supportedCount = facts.filter(f => f.supported).length;
      document.getElementById('factsCountBadge').textContent = `${supportedCount} / ${facts.length} Supported`;

      facts.forEach(f => {
        const fDiv = document.createElement('div');
        fDiv.className = `fact-item ${f.supported ? 'supported' : 'missing'}`;
        fDiv.innerHTML = `
          <span class="fact-badge ${f.supported ? 'supported' : 'missing'}">${f.supported ? 'SUPPORTED' : 'MISSED'}</span>
          <span class="fact-text">${f.fact || ''}</span>
        `;
        factsList.appendChild(fDiv);
      });

      // Documents Considered
      const docsAccordion = document.getElementById('docsAccordion');
      docsAccordion.innerHTML = '';
      const docs = data.considered_docs || [];
      document.getElementById('docsCountBadge').textContent = `${docs.length} Considered (${data.expected_doc_ids.length} Gold Target)`;

      docs.forEach((d, idx) => {
        const card = document.createElement('div');
        card.className = `doc-card ${d.is_gold ? 'gold-target' : ''}`;
        card.innerHTML = `
          <div class="doc-header" onclick="this.parentElement.classList.toggle('expanded')">
            <div class="doc-header-left">
              <span class="doc-id-tag">#${idx + 1} | ${d.doc_id}</span>
              <span class="doc-title">${d.title}</span>
            </div>
            <div class="doc-header-right">
              ${d.is_gold ? '<span class="gold-match-badge">🌟 GOLD TARGET MATCH</span>' : '<span class="source-pill">' + d.source_type + '</span>'}
              <span class="chevron-icon">▼</span>
            </div>
          </div>
          <div class="doc-content">${escapeHtml(d.text)}</div>
        `;
        docsAccordion.appendChild(card);
      });

      // Show missed docs if any
      (data.missed_gold_docs || []).forEach(d => {
        const card = document.createElement('div');
        card.className = 'doc-card missed-gold';
        card.innerHTML = `
          <div class="doc-header" onclick="this.parentElement.classList.toggle('expanded')">
            <div class="doc-header-left">
              <span class="doc-id-tag">MISSED GOLD DOC | ${d.doc_id}</span>
              <span class="doc-title">${d.title}</span>
            </div>
            <div class="doc-header-right">
              <span class="badge status-badge fail">MISSED BY RETRIEVER</span>
              <span class="chevron-icon">▼</span>
            </div>
          </div>
          <div class="doc-content">${escapeHtml(d.text)}</div>
        `;
        docsAccordion.appendChild(card);
      });

      // Reset live result box
      document.getElementById('liveResultBox').style.display = 'none';

    } catch (err) {
      console.error('Error fetching question detail:', err);
    }
  }

  function escapeHtml(text) {
    if (!text) return '';
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  const btnFixRun = document.getElementById('btnFixRun');
  const btnBatchRun = document.getElementById('btnBatchRun');

  // Single Question Fix & Re-run
  async function runFixForSelected() {
    if (!selectedQid) return;
    
    const origHtml = btnFixRun.innerHTML;
    btnFixRun.disabled = true;
    btnFixRun.innerHTML = `<div class="spinner" style="width:14px;height:14px;display:inline-block"></div> Running Agentic Refinement...`;

    try {
      const res = await fetch('/api/live_test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question_id: selectedQid, save_result: true })
      });
      const data = await res.json();

      // Refresh question view and metrics
      await selectQuestion(selectedQid);
      await loadOverview();
      await loadQuestions();

      const passStatus = data.eval_results.is_passed ? '✅ PASSED' : '❌ Still Needs Work';
      alert(`Re-Run Complete for ${selectedQid}!\n\nStatus: ${passStatus}\nCorrectness: ${data.eval_results.correctness}\nFact Completeness: ${data.eval_results.completeness_pct}%\n\nResult automatically saved to answers file.`);
    } catch (err) {
      alert('Error during re-run: ' + err.message);
    } finally {
      btnFixRun.disabled = false;
      btnFixRun.innerHTML = origHtml;
    }
  }

  if (btnFixRun) {
    btnFixRun.onclick = runFixForSelected;
  }

  // Live Test Click Handler
  btnLiveTest.onclick = runFixForSelected;

  // Batch Run Failed Questions
  if (btnBatchRun) {
    btnBatchRun.onclick = async () => {
      const failedItems = questionsData.filter(q => !q.is_passed);
      if (failedItems.length === 0) {
        alert('All loaded questions have already passed!');
        return;
      }

      if (!confirm(`Are you sure you want to sequential re-run all ${failedItems.length} failed questions?`)) {
        return;
      }

      btnBatchRun.disabled = true;
      const origBatchText = btnBatchRun.innerHTML;

      for (let i = 0; i < failedItems.length; i++) {
        const q = failedItems[i];
        btnBatchRun.innerHTML = `<div class="spinner" style="width:12px;height:12px;display:inline-block"></div> Fixing ${i+1}/${failedItems.length} (${q.question_id})`;
        selectQuestion(q.question_id);

        try {
          await fetch('/api/live_test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question_id: q.question_id, save_result: true })
          });
        } catch (e) {
          console.error(`Error fixing ${q.question_id}:`, e);
        }
      }

      btnBatchRun.disabled = false;
      btnBatchRun.innerHTML = origBatchText;
      await loadOverview();
      await loadQuestions();
      alert('Batch Re-Run Completed! Overview metrics updated.');
    };
  }

  // Event Listeners for Filters
  function setFilterTab(filterName, activeBtn) {
    currentFilter = filterName;
    [tabFailed, tabPassed, tabLong, tabAll].forEach(btn => {
      if (btn) btn.classList.remove('active');
    });
    if (activeBtn) activeBtn.classList.add('active');
    selectedQid = null;
    loadQuestions();
  }

  tabFailed.onclick = () => setFilterTab('failed', tabFailed);
  tabPassed.onclick = () => setFilterTab('passed', tabPassed);
  if (tabLong) tabLong.onclick = () => setFilterTab('long', tabLong);
  tabAll.onclick = () => setFilterTab('all', tabAll);

  searchInput.oninput = (e) => {
    searchQuery = e.target.value.trim();
    loadQuestions();
  };

  categorySelect.onchange = (e) => {
    currentCategory = e.target.value;
    loadQuestions();
  };

  async function loadDatasets() {
    if (!datasetSelect) return;
    try {
      const res = await fetch('/api/datasets');
      const data = await res.json();
      if (data.datasets && data.datasets.length > 0) {
        datasetSelect.innerHTML = '';
        data.datasets.forEach(d => {
          const opt = document.createElement('option');
          opt.value = d.filename;
          const label = `${d.count} Questions (${d.filename})`;
          opt.textContent = label;
          if (d.active) opt.selected = true;
          datasetSelect.appendChild(opt);
        });
      }
    } catch (e) {
      console.error('Failed to load datasets:', e);
    }
  }

  if (datasetSelect) {
    datasetSelect.onchange = async (e) => {
      const file = e.target.value;
      try {
        await fetch(`/api/switch_dataset?filename=${encodeURIComponent(file)}`);
        selectedQid = null;
        if (emptyState && detailContainer) {
          emptyState.style.display = 'block';
          detailContainer.style.display = 'none';
        }
        await loadOverview();
        await loadQuestions();
      } catch (err) {
        console.error('Failed to switch dataset:', err);
      }
    };
  }

  // Initial Load
  loadDatasets().then(() => {
    loadOverview();
    loadQuestions();
  });
});
