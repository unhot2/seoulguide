{
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const LOGO = '<svg width="20" height="20" viewBox="0 0 26 26" aria-hidden="true"><circle cx="13" cy="13" r="11" fill="none" stroke="#0052a4" stroke-width="3"/><path d="M13 6v8l5 3" stroke="#ef7c1c" stroke-width="3" fill="none" stroke-linecap="round"/></svg>';
const DAYS = ['일','월','화','수','목','금','토'];

const log = $('#log'), form = $('#f'), input = $('#q'), sendBtn = form.querySelector('button');
const now = new Date();
$('#today').textContent = `오늘 ${now.getMonth()+1}월 ${now.getDate()}일 ${DAYS[now.getDay()]}요일`;

// ---- 지도 ----
const map = L.map('map', {zoomControl: true}).setView([37.5665, 126.978], 12);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'
}).addTo(map);
const layer = L.layerGroup().addTo(map);
let current = [], sel = -1, cardsEl = null, currentRoute = null;

const pinIcon = (i, on) => L.divIcon({className: '', iconSize: on ? [36,36] : [30,30], iconAnchor: on ? [18,36] : [15,30],
  html: `<div class="pin${on ? ' on' : ''}"><span>${i+1}</span></div>`});
const stIcon = L.divIcon({className: '', iconSize: [16,16], iconAnchor: [8,8], html: '<div class="stm"></div>'});

// 길찾기 경로: 구간별 호선 색 선, 출발·환승·도착 역 핀, 마지막 도보는 점선
function drawRoute(rt, pts) {
  const segs = [];
  rt.path.forEach(n => {
    const last = segs[segs.length - 1];
    if (last && last.line === n.line) last.pts.push([n.lat, n.lng]);
    else segs.push({line: n.line, color: n.color, pts: [[n.lat, n.lng]]});
  });
  segs.forEach(sg => { if (sg.pts.length > 1) L.polyline(sg.pts, {color: sg.color, weight: 6, opacity: .85}).addTo(layer); pts.push(...sg.pts); });
  rt.stations.forEach(st => {
    const leg = rt.legs.find(l => l.board === st.label) || rt.legs.find(l => l.alight === st.label) || rt.legs[0];
    const color = leg ? leg.color : '#555';
    const ic = L.divIcon({className: '', iconSize: [22, 22], iconAnchor: [11, 11],
      html: `<div class="rst" style="border-color:${color}">${st.kind === '출발' ? '출' : st.kind === '환승' ? '환' : '도'}</div>`});
    L.marker([st.lat, st.lng], {icon: ic, zIndexOffset: 900, title: st.label}).bindTooltip(`${st.kind} ${st.label}`, {direction: 'top'}).addTo(layer);
    pts.push([st.lat, st.lng]);
  });
  const end = rt.stations[rt.stations.length - 1];
  if (end && current[0]) L.polyline([[end.lat, end.lng], [current[0].lat, current[0].lng]], {color: '#333', weight: 3, dashArray: '2 8'}).addTo(layer);
}

function drawMap(fit) {
  layer.clearLayers();
  if (!current.length && !currentRoute) { $('#mapSub').textContent = ''; return; }
  const pts = [], seen = new Set();
  if (currentRoute) drawRoute(currentRoute, pts);
  current.forEach((p, i) => {
    const m = L.marker([p.lat, p.lng], {icon: pinIcon(i, i === sel), zIndexOffset: i === sel ? 1000 : 0, title: p.name});
    m.on('click', () => select(i));
    m.addTo(layer); pts.push([p.lat, p.lng]);
    if (p.station_latlng && !currentRoute && !seen.has(p.nearest_subway)) {
      seen.add(p.nearest_subway);
      L.marker(p.station_latlng, {icon: stIcon, title: p.nearest_subway}).bindTooltip(p.nearest_subway, {direction: 'bottom'}).addTo(layer);
      pts.push(p.station_latlng);
    }
    if (i === sel && p.station_latlng && !currentRoute) {
      L.polyline([[p.lat, p.lng], p.station_latlng], {color: '#ef7c1c', weight: 3, dashArray: '2 8'}).addTo(layer);
    }
  });
  if (fit && pts.length) map.fitBounds(pts, {padding: [36, 36], maxZoom: 16});
  const gus = [...new Set(current.map(p => p.district))];
  $('#mapSub').textContent = currentRoute ? `${currentRoute.origin_station} → ${currentRoute.dest_station}` : gus.slice(0, 3).join(' · ');
}

function showDetail() {
  const p = current[sel];
  if (!p) { $('#detail').innerHTML = '<p>장소 카드나 지도 핀을 누르면 자세한 정보가 나와요.</p>'; return; }
  $('#detail').innerHTML = `<h3>${sel+1}. ${esc(p.name)}</h3>
    ${p.description ? `<p>${esc(p.description)}</p>` : ''}
    <p>${esc(p.address)}${p.approx_location ? ' (동 단위 대략 위치)' : ''}${p.phone ? ' · ' + esc(p.phone) : ''}</p>
    ${p.homepage ? `<p><a href="${esc(p.homepage)}" target="_blank" rel="noopener">홈페이지 열기</a></p>` : ''}`;
}

function select(i) {
  sel = i;
  if (cardsEl) cardsEl.querySelectorAll('.pc').forEach((c, j) => c.classList.toggle('sel', j === i));
  drawMap(false);
  map.panTo([current[i].lat, current[i].lng]);
  showDetail();
}

// ---- 카드 ----
const isFree = p => p.is_free;
const card = (p, i) => `<article class="pc" data-i="${i}" tabindex="0">
  <header><span class="num">${i+1}</span><div><h3>${esc(p.name)}</h3><div class="meta">${esc(p.category)}${p.sub_category ? ' · ' + esc(p.sub_category) : ''} · ${esc(p.district)}</div></div></header>
  ${p.nearest_subway ? `<div class="stn"><i class="ring"></i><strong>${esc(p.nearest_subway)}</strong><span class="dist">${p.nearest_subway_m}m · 도보 ${p.walk_min}분</span>${p.approx_location ? '<span class="approx">동 중심 기준 대략 거리</span>' : ''}</div>` : ''}
  <dl class="facts">
    <dt>요금</dt><dd>${isFree(p) ? '<span class="free">무료</span>' : (p.fee ? esc(p.fee) : '<em class="none">정보 없음</em>')}</dd>
    <dt>운영</dt><dd>${p.hours ? esc(p.hours) : '<em class="none">정보 없음</em>'}</dd>
    <dt>휴관</dt><dd>${p.closed_days ? esc(p.closed_days) : '<em class="none">정보 없음</em>'}</dd>
  </dl>
  ${/(매주|매)\s*[^,]{0,4}월요일|^월요일/.test(p.closed_days) ? '<span class="warn">월요일은 쉬어요</span>' : ''}
  <div class="acts"><button type="button" data-act="map">지도에서 보기</button>${p.homepage ? `<a href="${esc(p.homepage)}" target="_blank" rel="noopener">홈페이지</a>` : ''}</div>
</article>`;

// ---- LLM 설명 (카드가 먼저 뜨고, 설명은 따로 불러온다) ----
let LLM_ON = false;
async function explainLater(text, d, body) {
  const box = document.createElement('div');
  box.className = 'llm';
  box.innerHTML = '<div class="llm-h">AI 설명 <span class="llm-wait">작성 중</span><span class="typing" aria-label="설명 작성 중"><i></i><i></i><i></i></span></div>';
  body.insertBefore(box, body.querySelector('.cards') || body.querySelector('.src') || null);
  try {
    const r = await fetch('/api/explain', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, ids: d.places.map(p => p.id), conditions: d.filters.map(f => f.value), notes: d.notes || [], route: d.route || null})});
    const e = await r.json();
    if (!r.ok || !e.llm_used) { box.remove(); return; }
    // 줄바꿈 유지, [n] 은 해당 카드 선택 버튼으로
    const html = esc(e.text).split('\n').map(line =>
      line.replace(/\[(\d+)\]/g, (m, n) => +n >= 1 && +n <= d.places.length
        ? `<button class="ref" data-i="${+n - 1}" title="${esc(d.places[+n - 1].name)} 보기">${n}</button>` : m)).join('<br>');
    const cut = e.grounded_check && e.grounded_check.removed && e.grounded_check.removed.length;
    box.innerHTML = `<div class="llm-h">AI 설명 <span class="llm-m">${esc(e.model)} · ${(e.ms / 1000).toFixed(1)}초</span></div><p>${html}</p>
      <div class="llm-note">카드 정보만 근거로 작성했어요.${cut ? ` 근거를 확인할 수 없는 문장 ${cut}개는 뺐어요.` : ''} 방문 전 운영 정보를 꼭 확인하세요.</div>`;
    box.addEventListener('click', ev => { const b = ev.target.closest('.ref'); if (b) select(+b.dataset.i); });
  } catch (err) { box.remove(); }
}

// ---- 길찾기 상자 ----
function routeBlock(d) {
  const rt = d.route, lk = d.links || {};
  const links = (lk.kakao || lk.naver) ? `<div class="rlinks">${lk.kakao ? `<a href="${esc(lk.kakao)}" target="_blank" rel="noopener">카카오맵 길찾기</a>` : ''}${lk.naver ? `<a href="${esc(lk.naver)}" target="_blank" rel="noopener">네이버지도 길찾기</a>` : ''}</div>` : '';
  if (!rt) return links;
  const legs = rt.legs.map((l, i) => `${i ? `<li class="rx">환승 · ${esc(l.board)}</li>` : ''}
    <li><span class="lb" style="background:${l.color}">${esc(l.line)}</span><span>${esc(l.board)} → ${esc(l.alight)}</span><em>${l.stops}개 역</em></li>`).join('');
  const alts = (rt.alternatives || []).map(x => `${esc(x.station)} 하차 시 약 ${x.total_min}분`).join(', ');
  const alt = rt.walk_m ? `<div class="ralt">하차역 <b>${esc(rt.dest_station)}</b>: 열차와 도보를 합친 시간이 가장 짧은 역이에요${alts ? ` (${alts})` : ''}. 카드의 '가까운 역'과 다를 수 있어요.</div>` : '';
  const walk = rt.walk_m ? `<li class="rw"><span class="lb walk">도보</span><span>${esc(rt.dest_station)} → ${esc(rt.dest)}</span><em>약 ${rt.walk_m}m · ${rt.walk_min}분</em></li>` : '';
  return `<div class="route"><div class="rh">${esc(rt.origin)} → ${esc(rt.dest)} <b>약 ${rt.total_min}분</b><small>추정 · 환승 ${rt.transfers}번 · 열차 약 ${rt.ride_min}분</small></div>
    <ol>${legs}${walk}</ol>${alt}${links}<div class="rnote">서울교통공사 1~8호선 역간 소요시간 기준 추정이에요. 배차·환승 거리에 따라 달라요.</div></div>`;
}

// ---- 대화 ----
function addMe(text) {
  $('#empty')?.remove();
  const d = document.createElement('div'); d.className = 'me'; d.textContent = text;
  log.appendChild(d);
}
function addBot() {
  const d = document.createElement('div'); d.className = 'bot';
  d.innerHTML = `<div class="av">${LOGO}</div><div><div class="typing" aria-label="답변 작성 중"><i></i><i></i><i></i></div></div>`;
  log.appendChild(d); d.scrollIntoView({block: 'end'});
  return d;
}

async function ask(text) {
  text = text.trim(); if (!text) return;
  addMe(text); input.value = ''; sendBtn.disabled = true;
  if ($('#title').textContent === '새 대화') { $('#title').textContent = text.slice(0, 30); addHist(text); }
  const bot = addBot(), body = bot.lastElementChild;
  try {
    const r = await fetch('/api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({message: text})});
    if (!r.ok) throw new Error(r.status);
    const d = await r.json();
    current = d.places; sel = current.length ? 0 : -1; currentRoute = d.route || null;
    body.innerHTML = `<p>${esc(d.answer)}</p>
      ${routeBlock(d)}
      ${d.filters.length ? `<div class="filters">${d.filters.map(f => `<span>${f.label ? esc(f.label) + ' ' : ''}<b>${esc(f.value)}</b></span>`).join('')}</div>` : ''}
      ${current.length ? `<div class="cards">${current.map(card).join('')}</div>` : ''}
      ${current.length ? `<div class="src"><span>참고한 데이터 ${current.length}건</span><span>출처: ${d.sources.map(esc).join(', ')}</span><span>검색: ${esc(d.retriever)}</span><span>역 거리는 직선거리 기준</span></div>` : ''}`;
    cardsEl = body.querySelector('.cards');
    if (cardsEl) {
      cardsEl.addEventListener('click', e => { const a = e.target.closest('.pc'); if (a && !e.target.closest('a')) select(+a.dataset.i); });
      cardsEl.addEventListener('keydown', e => { const a = e.target.closest('.pc'); if (a && e.key === 'Enter') select(+a.dataset.i); });
      cardsEl.querySelector('.pc').classList.add('sel');
    }
    map.invalidateSize(); drawMap(true); showDetail();
    if ((current.length || d.route) && LLM_ON) explainLater(text, d, body);
  } catch (err) {
    bot.classList.add('err');
    body.innerHTML = '<p>답변을 가져오지 못했어요. 서버가 켜져 있는지 확인해 주세요.</p>';
  } finally {
    sendBtn.disabled = false; input.focus();
    bot.scrollIntoView({block: 'start', behavior: 'smooth'});
  }
}

form.addEventListener('submit', e => { e.preventDefault(); ask(input.value); });
$('#sugg').addEventListener('click', e => { const b = e.target.closest('button'); if (b) ask(b.textContent); });

// ---- 사이드바 ----
const HKEY = 'seoul-guide-history';
const loadHist = () => { try { return JSON.parse(localStorage.getItem(HKEY)) || []; } catch { return []; } };
function renderHist() {
  $('#hist').innerHTML = loadHist().map(h => `<li><button type="button">${esc(h)}</button></li>`).join('') || '<li></li>';
}
function addHist(t) {
  const h = [t, ...loadHist().filter(x => x !== t)].slice(0, 8);
  try { localStorage.setItem(HKEY, JSON.stringify(h)); } catch {}
  renderHist();
}
$('#hist').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { newChat(); ask(b.textContent); } });
function newChat() {
  log.innerHTML = '<div class="empty" id="empty"><h3>어디로 가 볼까요?</h3><p>지역, 장소 종류, 요금, 가까운 지하철역 같은 조건을 편하게 적어 주세요.</p></div>';
  $('#title').textContent = '새 대화'; current = []; sel = -1; currentRoute = null; layer.clearLayers();
  $('#detail').innerHTML = '<p>장소 카드나 지도 핀을 누르면 자세한 정보가 나와요.</p>';
  $('#side').classList.remove('open');
}
$('#newChat').addEventListener('click', newChat);
$('#menu').addEventListener('click', () => $('#side').classList.toggle('open'));
$('#cats').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { $('#side').classList.remove('open'); ask(`${b.dataset.c} 추천해줘`); } });

fetch('/api/meta').then(r => r.json()).then(m => {
  LLM_ON = !!(m.llm && m.llm.available);
  $('#cats').innerHTML = m.categories.map(([c, n]) => `<button type="button" data-c="${esc(c)}">${esc(c)}<b>${n}</b></button>`).join('');
  $('#foot').textContent = `장소 ${m.total.toLocaleString()}곳 · ${m.districts}개 자치구 · 검색: ${m.retriever}`;
}).catch(() => { $('#foot').textContent = '데이터를 불러오지 못했어요.'; });

renderHist();
window.addEventListener('resize', () => map.invalidateSize());
}
