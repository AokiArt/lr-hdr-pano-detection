// SSE connection
let eventSource = null;

// DOM refs
const $ = id => document.getElementById(id);

// Multi-select folder state: Set of selected folder paths
let selectedFolders = new Set();

// Parameter ID → display format
const FMT = {
  max_bracket_gap: v => v + 's',
  max_displacement_ratio: v => Number(v).toFixed(1) + '%',
  scale_tolerance: v => v + '%',
  inliers_disp_only: v => v,
  min_ev_range: v => Number(v).toFixed(1),
  blur_ratio_threshold_hdr: v => Number(v).toFixed(2),
  orphan_time_window: v => v + 's',
  cluster_gap_max: v => v + 's',
  panorama_disp_min: v => Number(v).toFixed(1) + '%',
  panorama_disp_max: v => Number(v).toFixed(1) + '%',
  panorama_disp_max_aerial: v => Number(v).toFixed(1) + '%',
  pano_scale_tolerance: v => v + '%',
  center_disp_min: v => Number(v).toFixed(1) + '%',
  duplicate_disp_max: v => Number(v).toFixed(1) + '%',
  blur_ratio_threshold_pano: v => Number(v).toFixed(2),
  inliers_disp_only_pano: v => v,
};

// Bind slider value display updates
document.querySelectorAll('input[type=range]').forEach(slider => {
  const valEl = $('val_' + slider.id);
  if (!valEl) return;
  const fmt = FMT[slider.id] || (v => v);
  slider.addEventListener('input', () => {
    valEl.textContent = fmt(slider.value);
  });
});

// --- Dual range slider (panorama displacement) ---
(function setupDualRange() {
  const minSlider = $('panorama_disp_min');
  const maxSlider = $('panorama_disp_max');
  if (!minSlider || !maxSlider) return;

  const minGap = 0.5; // minimum gap between thumbs

  function syncRange() {
    let minVal = parseFloat(minSlider.value);
    let maxVal = parseFloat(maxSlider.value);

    // Prevent crossing
    if (minVal >= maxVal - minGap) {
      if (document.activeElement === minSlider) {
        minVal = maxVal - minGap;
        minSlider.value = minVal;
      } else {
        maxVal = minVal + minGap;
        maxSlider.value = maxVal;
      }
    }

    // Update display
    $('val_pano_disp_range').textContent =
      FMT.panorama_disp_min(minSlider.value) + ' — ' +
      FMT.panorama_disp_max(maxSlider.value);

    // Update track highlight
    const min = parseFloat(minSlider.min);
    const max = parseFloat(maxSlider.max);
    const pctMin = ((minSlider.value - min) / (max - min)) * 100;
    const pctMax = ((maxSlider.value - min) / (max - min)) * 100;
    maxSlider.style.background =
      `linear-gradient(to right, transparent ${pctMin}%, var(--border) ${pctMin}%, var(--border) ${pctMax}%, transparent ${pctMax}%)`;
  }

  minSlider.addEventListener('input', syncRange);
  maxSlider.addEventListener('input', syncRange);
  syncRange(); // initial
})();

// --- Native file picker for .lrcat ---
$('btn_catalog').addEventListener('click', async () => {
  try {
    const resp = await fetch('/api/pick-lrcat', { method: 'POST' });
    const data = await resp.json();
    if (data.path) {
      $('catalog_path').value = data.path;
      loadFolderTree(data.path);
    } else if (data.cancelled) {
      // User cancelled — do nothing
    } else if (data.error) {
      addLog('文件选择失败: ' + data.error, 'error');
    }
  } catch (e) {
    addLog('文件选择失败: ' + e.message, 'error');
  }
});

// Load folder tree when catalog path is manually entered
$('catalog_path').addEventListener('blur', () => {
  const path = $('catalog_path').value.trim();
  if (path) loadFolderTree(path);
});
$('catalog_path').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    const path = $('catalog_path').value.trim();
    if (path) loadFolderTree(path);
  }
});

// --- Folder tree ---
let folderTreeData = null;

async function loadFolderTree(catalogPath) {
  const section = $('folder_section');
  const tree = $('folder_tree');
  section.style.display = 'block';
  tree.innerHTML = '<div class="folder-loading">正在读取目录结构...</div>';
  selectedFolders.clear();
  updateSelectedDisplay();

  try {
    const resp = await fetch('/api/catalog/folders', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ catalog_path: catalogPath }),
    });
    const data = await resp.json();
    if (data.error) {
      tree.innerHTML = '<div class="folder-loading error">读取失败: ' + data.error + '</div>';
      return;
    }
    folderTreeData = data.roots;
    renderFolderTree(folderTreeData);
  } catch (e) {
    tree.innerHTML = '<div class="folder-loading error">网络错误: ' + e.message + '</div>';
  }
}

function getAllPaths(node) {
  // Collect this node's path + all descendant paths
  const paths = [];
  if (node.path) paths.push(node.path);
  if (node.children) {
    for (const child of node.children) {
      paths.push(...getAllPaths(child));
    }
  }
  return paths;
}

function getNodeByPath(roots, targetPath) {
  for (const root of roots) {
    for (const child of root.children || []) {
      const found = _findInChildren(child, targetPath);
      if (found) return found;
    }
  }
  return null;
}

function _findInChildren(node, targetPath) {
  if (node.path === targetPath) return node;
  if (node.children) {
    for (const child of node.children) {
      const found = _findInChildren(child, targetPath);
      if (found) return found;
    }
  }
  return null;
}

function renderFolderTree(roots) {
  const tree = $('folder_tree');
  if (!roots || roots.length === 0) {
    tree.innerHTML = '<div class="folder-loading">未找到文件夹</div>';
    return;
  }

  let html = '';
  for (const root of roots) {
    const rootName = escHtml(root.name);
    const allRootPaths = [];
    for (const child of root.children || []) {
      allRootPaths.push(...getAllPaths(child));
    }
    const allSelected = allRootPaths.length > 0 && allRootPaths.every(p => selectedFolders.has(p));
    const someSelected = allRootPaths.some(p => selectedFolders.has(p));
    const rootChecked = allSelected ? 'checked' : (someSelected ? 'indeterminate' : '');

    html += '<div class="folder-root">';
    html += '<div class="folder-root-name">';
    html += '<input type="checkbox" class="root-checkbox" '
          + 'data-root="' + escAttr(rootName) + '" '
          + rootChecked + ' '
          + 'onchange="toggleRoot(this, \'' + escAttr(rootName) + '\')">';
    html += '<span>' + rootName + '</span>';
    html += '</div>';
    html += renderFolderChildren(root.children || [], 0);
    html += '</div>';
  }

  tree.innerHTML = html;

  // Bind arrow click events for expand/collapse
  tree.querySelectorAll('.folder-arrow:not(.leaf)').forEach(arrow => {
    arrow.addEventListener('click', (e) => {
      e.stopPropagation();
      const node = arrow.closest('.folder-node');
      const children = node.querySelector(':scope > .folder-children');
      if (children) {
        const isCollapsed = children.classList.contains('collapsed');
        children.classList.toggle('collapsed', !isCollapsed);
        arrow.classList.toggle('expanded', isCollapsed);
      }
    });
  });

  // Bind folder name click to toggle checkbox
  tree.querySelectorAll('.folder-name').forEach(name => {
    name.addEventListener('click', (e) => {
      e.stopPropagation();
      const row = name.closest('.folder-row');
      const cb = row.querySelector('.folder-checkbox');
      if (cb) {
        cb.checked = !cb.checked;
        cb.dispatchEvent(new Event('change', { bubbles: true }));
      }
    });
  });
}

function renderFolderChildren(children, level) {
  if (!children || children.length === 0) return '';
  let html = '<div class="folder-children' + (level > 0 ? ' collapsed' : '') + '">';
  for (const child of children) {
    const hasKids = child.children && child.children.length > 0;
    const isChecked = selectedFolders.has(child.path) ? 'checked' : '';

    html += '<div class="folder-node">';
    html += '<div class="folder-row" data-path="' + escAttr(child.path) + '">';
    if (hasKids) {
      html += '<span class="folder-arrow' + (level === 0 ? ' expanded' : '') + '">▶</span>';
    } else {
      html += '<span class="folder-arrow leaf">▶</span>';
    }
    html += '<input type="checkbox" class="folder-checkbox" '
          + 'data-path="' + escAttr(child.path) + '" '
          + isChecked + '>';
    html += '<span class="folder-name">' + escHtml(child.name) + '</span>';
    html += '</div>';
    if (hasKids) {
      html += renderFolderChildren(child.children, level + 1);
    }
    html += '</div>';
  }
  html += '</div>';
  return html;
}

// --- Tree checkbox logic ---

function toggleRoot(checkbox, rootName) {
  const rootDiv = checkbox.closest('.folder-root');
  const allCheckboxes = rootDiv.querySelectorAll('.folder-checkbox');
  const isChecked = checkbox.checked;
  for (const cb of allCheckboxes) {
    cb.checked = isChecked;
    const path = cb.dataset.path;
    if (isChecked) {
      selectedFolders.add(path);
    } else {
      selectedFolders.delete(path);
    }
  }
  updateSelectedDisplay();
  updateRootCheckboxStates();
}

// Delegated event listener for folder checkboxes
document.addEventListener('change', function(e) {
  if (!e.target.classList.contains('folder-checkbox')) return;

  const cb = e.target;
  const path = cb.dataset.path;
  const nodeDiv = cb.closest('.folder-node');

  if (cb.checked) {
    selectedFolders.add(path);
    // Also select all descendants
    if (nodeDiv) {
      const descCheckboxes = nodeDiv.querySelectorAll('.folder-checkbox');
      for (const dc of descCheckboxes) {
        if (dc !== cb) {
          dc.checked = true;
          selectedFolders.add(dc.dataset.path);
        }
      }
    }
  } else {
    selectedFolders.delete(path);
    // Also deselect all descendants
    if (nodeDiv) {
      const descCheckboxes = nodeDiv.querySelectorAll('.folder-checkbox');
      for (const dc of descCheckboxes) {
        if (dc !== cb) {
          dc.checked = false;
          selectedFolders.delete(dc.dataset.path);
        }
      }
    }
  }
  updateSelectedDisplay();
  updateRootCheckboxStates();
});

function updateRootCheckboxStates() {
  document.querySelectorAll('.root-checkbox').forEach(rcb => {
    const rootDiv = rcb.closest('.folder-root');
    const allCBs = rootDiv.querySelectorAll('.folder-checkbox');
    const total = allCBs.length;
    let checked = 0;
    for (const cb of allCBs) {
      if (cb.checked) checked++;
    }
    if (total === 0) {
      rcb.checked = false;
      rcb.indeterminate = false;
    } else if (checked === total) {
      rcb.checked = true;
      rcb.indeterminate = false;
    } else if (checked === 0) {
      rcb.checked = false;
      rcb.indeterminate = false;
    } else {
      rcb.checked = false;
      rcb.indeterminate = true;
    }
  });
}

function updateSelectedDisplay() {
  const display = $('selected_path_display');
  const count = selectedFolders.size;
  if (count === 0) {
    display.textContent = '全部';
    display.style.color = 'var(--text-dim)';
  } else {
    display.textContent = '已选 ' + count + ' 个文件夹';
    display.style.color = 'var(--accent2)';
  }
}

function escHtml(s) {
  const div = document.createElement('div');
  div.textContent = s;
  return div.innerHTML;
}

function escAttr(s) {
  return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// --- Collect config ---
function collectConfig() {
  const config = {};
  document.querySelectorAll('input[type=range]').forEach(slider => {
    config[slider.id] = parseFloat(slider.value);
  });
  // Catalog path
  config.catalog_path = $('catalog_path').value;
  // Folder filter: array of selected paths, or empty string for all
  const folders = Array.from(selectedFolders);
  config.folder_filter = folders.length > 0 ? folders : '';
  // Colors
  config.hdr_color = $('hdr_color').value;
  config.pano_color = $('pano_color').value;
  return config;
}

function collectSteps() {
  const steps = [];
  if ($('step_hdr').checked) steps.push('hdr');
  if ($('step_pano').checked) steps.push('pano');
  if ($('step_hdr_pano').checked) steps.push('hdr_pano');
  return steps;
}

// --- Log ---
function addLog(msg, cls = '') {
  const log = $('log');
  if (log.querySelector('.log-empty')) log.innerHTML = '';
  const div = document.createElement('div');
  div.className = 'log-line ' + (cls || '');
  div.textContent = msg;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

// --- SSE ---
function connectSSE() {
  if (eventSource) eventSource.close();
  eventSource = new EventSource('/api/stream');
  eventSource.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.msg) addLog(data.msg);
  };
  eventSource.onerror = () => {
    setTimeout(connectSSE, 2000);
  };
}

// --- Start detection ---
$('btn_start').addEventListener('click', async () => {
  const steps = collectSteps();
  if (steps.length === 0) {
    addLog('请至少选择一个检测步骤', 'error');
    return;
  }
  const config = collectConfig();
  if (!config.catalog_path) {
    addLog('请选择 Lightroom Catalog 文件', 'error');
    return;
  }

  // Recommend running HDR before pano/hdr_pano if order seems wrong
  if (steps.includes('pano') && !steps.includes('hdr')) {
    addLog('提示：全景检测会排除已标绿的照片，建议先运行 HDR 步骤', 'info');
  }
  if (steps.includes('hdr_pano') && !steps.includes('hdr')) {
    addLog('提示：HDR全景需要 HDR 的 bracket_groups.json，建议同时勾选 HDR', 'info');
  }

  $('btn_start').disabled = true;
  $('status').textContent = '运行中...';
  $('status').className = 'status-running';
  modalShown = false;  // reset for new run

  connectSSE();

  try {
    const resp = await fetch('/api/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config, steps }),
    });
    const data = await resp.json();
    if (data.error) {
      addLog('ERROR: ' + data.error, 'error');
      $('status').textContent = '失败';
      $('status').className = 'status-idle';
      $('btn_start').disabled = false;
    }
  } catch (e) {
    addLog('网络错误: ' + e.message, 'error');
    $('btn_start').disabled = false;
    $('status').textContent = '错误';
    $('status').className = 'status-idle';
  }
});

// --- Completion modal ---
let modalShown = false;
let restartInProgress = false;

function showCompletionModal() {
  if (modalShown) return;
  modalShown = true;

  $('modal_overlay').style.display = 'flex';
  $('modal_title').textContent = '检测完成';
  $('modal_msg').textContent = '所有检测步骤已执行完毕。Lightroom 需要重启后才能看到标记的颜色标签。';
  $('modal_status').style.display = 'none';
  $('modal_status').textContent = '';
  $('modal_restart_btn').disabled = false;
  $('modal_restart_btn').textContent = '重启 Lightroom';
}

$('modal_close_btn').addEventListener('click', () => {
  $('modal_overlay').style.display = 'none';
});

$('modal_restart_btn').addEventListener('click', async () => {
  if (restartInProgress) return;
  restartInProgress = true;

  $('modal_restart_btn').disabled = true;
  $('modal_restart_btn').textContent = '重启中...';
  $('modal_status').style.display = 'block';
  $('modal_status').textContent = '正在关闭 Lightroom Classic...';

  // Connect SSE to get restart progress
  if (eventSource) eventSource.close();
  eventSource = new EventSource('/api/stream');
  eventSource.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.msg) {
      if (data.msg === 'LR_RESTART_DONE') {
        $('modal_status').textContent += '\n✓ 重启完成';
        $('modal_restart_btn').textContent = '已完成';
        eventSource.close();
      } else {
        $('modal_status').textContent += '\n' + data.msg;
      }
    }
  };
  eventSource.onerror = () => {
    // reconnect
    setTimeout(() => {
      if (eventSource && eventSource.readyState === EventSource.CLOSED) {
        // ignore
      }
    }, 2000);
  };

  try {
    await fetch('/api/restart-lightroom', { method: 'POST' });
  } catch (e) {
    $('modal_status').textContent += '\n错误: ' + e.message;
    $('modal_restart_btn').disabled = false;
    $('modal_restart_btn').textContent = '重试';
    restartInProgress = false;
  }
});

// Watch for completion by polling
setInterval(() => {
  if ($('status').className === 'status-running') {
    const logText = $('log').textContent || '';
    if (logText.includes('检测完成') || logText.includes('DONE')) {
      $('status').textContent = '完成';
      $('status').className = 'status-done';
      $('btn_start').disabled = false;
      showCompletionModal();
    }
  }
}, 2000);

// --- Clear Labels ---
$('btn_clear_labels').addEventListener('click', async () => {
  const catalogPath = $('catalog_path').value.trim();
  if (!catalogPath) {
    addLog('请先选择 Catalog 文件', 'error');
    return;
  }

  const folders = Array.from(selectedFolders);
  if (folders.length === 0) {
    addLog('请先在目录树中勾选要清除标签的文件夹', 'error');
    return;
  }

  const confirmed = confirm(
    '确认清除 ' + folders.length + ' 个选中文件夹中所有照片的标签？\n\n' +
    '将清除：颜色标签、星级、旗标（pick/reject）、堆叠\n' +
    '文件夹: ' + folders.slice(0, 5).join(', ') + (folders.length > 5 ? ' ...' : '') + '\n\n' +
    '此操作不可撤销。'
  );

  if (!confirmed) return;

  addLog('正在清除标签...', 'info');

  try {
    const resp = await fetch('/api/clear-labels', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        catalog_path: catalogPath,
        folder_filter: folders,
      }),
    });
    const data = await resp.json();
    if (data.error) {
      addLog('清除失败: ' + data.error, 'error');
    } else {
      addLog(data.message, 'success');
    }
  } catch (e) {
    addLog('网络错误: ' + e.message, 'error');
  }
});

// --- Init ---
console.log('LR 检测工具 UI 已就绪');
addLog('请点击「选择」按钮选取 .lrcat 文件，然后在目录树中勾选目标文件夹');

// Auto-load folder tree if catalog path has a default value
(function initDefaultCatalog() {
  const defaultPath = $('catalog_path').value.trim();
  if (defaultPath) {
    loadFolderTree(defaultPath);
  }
})();
