import uvicorn
import os
import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from datetime import datetime
import sqlite3

# ==========================================
# API КЛЮЧ (Берется из настроек Render)
# ==========================================
API_KEY = os.getenv("ODDS_API_KEY", "")

# ==========================================
# МАТЕМАТИКА
# ==========================================
def devig(odds):
    """Убираем маржу букмекера из коэффициентов"""
    raw = {k: 1.0 / v for k, v in odds.items() if v > 0}
    s = sum(raw.values())
    return {k: v / s for k, v in raw.items()} if s > 0 else odds

def find_value(fair_probs, best_odds, min_edge=0.03):
    """Ищем ставки, где кэф больше справедливого"""
    bets = []
    for out in fair_probs:
        if out in best_odds:
            p, o = fair_probs[out], best_odds[out]
            edge = p * o - 1.0
            if edge >= min_edge:
                bets.append({"outcome": out, "model_prob": round(p, 4), "odds": round(o, 2), "edge_pct": round(edge * 100, 2)})
    return sorted(bets, key=lambda x: -x["edge_pct"])

# ==========================================
# БАЗА ДАННЫХ
# ==========================================
def init_db():
    con = sqlite3.connect("sportedge.db")
    con.execute("CREATE TABLE IF NOT EXISTS bets (id INTEGER PRIMARY KEY, date TEXT, sport TEXT, match TEXT, outcome TEXT, odds REAL, stake REAL, status TEXT DEFAULT 'pending', payout REAL)")
    con.commit(); con.close()

def place_bet(sport, match, outcome, odds, stake):
    con = sqlite3.connect("sportedge.db")
    con.execute("INSERT INTO bets (date, sport, match, outcome, odds, stake) VALUES (?,?,?,?,?,?)", (datetime.now().strftime("%Y-%m-%d"), sport, match, outcome, odds, stake))
    con.commit(); con.close()

def resolve_bet(bet_id, won):
    con = sqlite3.connect("sportedge.db")
    cur = con.cursor()
    cur.execute("SELECT odds, stake FROM bets WHERE id=?", (bet_id,))
    row = cur.fetchone()
    if row:
        payout = row[1] * row[0] if won else 0
        con.execute("UPDATE bets SET status=?, payout=? WHERE id=?", ("won" if won else "lost", payout, bet_id))
        con.commit()
    con.close()

def get_stats():
    con = sqlite3.connect("sportedge.db")
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM bets ORDER BY id DESC").fetchall()]
    con.close()
    res = [r for r in rows if r["status"] != 'pending']
    staked = sum(r["stake"] for r in res)
    pnl = sum(r["payout"] for r in res) - staked
    return {"total": len(rows), "pending": len(rows)-len(res), "resolved": len(res), "pnl": round(pnl, 2), "roi": round(pnl/staked*100, 2) if staked else 0, "history": rows}

# ==========================================
# ПОЛУЧЕНИЕ РЕАЛЬНЫХ ДАННЫХ (The Odds API)
# ==========================================
app = FastAPI()
init_db()
state = {'matches': []}

@app.on_event("startup")
def startup():
    global state
    if not API_KEY:
        print("ВНИМАНИЕ: API ключ не найден. Показываем пустой экран.")
        return
        
    print("Загрузка реальных матчей с The Odds API...")
    try:
        # Запрашиваем футбол и хоккей (Европа)
        url = f"https://api.the-odds-api.com/v4/sports/upcoming/odds/?apiKey={API_KEY}&regions=eu&markets=h2h&oddsFormat=decimal"
        res = requests.get(url)
        if res.status_code == 200:
            data = res.json()
            processed = []
            
            for match in data:
                # Берем только футбол и хоккей
                if "soccer" not in match['sport_key'] and "icehockey" not in match['sport_key']:
                    continue
                
                # Собираем лучшие коэффициенты от разных букмекеров
                best_odds = {"home": 0, "away": 0, "draw": 0}
                for bm in match.get('bookmakers', []):
                    for market in bm.get('markets', []):
                        if market['key'] == 'h2h':
                            for outcome in market['outcomes']:
                                name = outcome['name']
                                price = outcome['price']
                                if name == match['home_team']: best_odds['home'] = max(best_odds['home'], price)
                                elif name == match['away_team']: best_odds['away'] = max(best_odds['away'], price)
                                elif name == 'Draw': best_odds['draw'] = max(best_odds['draw'], price)
                
                if best_odds['home'] == 0: continue # Пропускаем, если нет кэфов
                
                # Считаем "справедливые" вероятности (консенсус букмекеров)
                valid_odds = {k: v for k, v in best_odds.items() if v > 0}
                fair_probs = devig(valid_odds)
                
                # Ищем value
                value_bets = find_value(fair_probs, best_odds, min_edge=0.02)
                
                processed.append({
                    "sport": "football" if "soccer" in match['sport_key'] else "hockey",
                    "home": match['home_team'],
                    "away": match['away_team'],
                    "time": match['commence_time'],
                    "odds": valid_odds,
                    "value": value_bets
                })
            
            state['matches'] = processed
            print(f"Успешно загружено {len(processed)} матчей!")
        else:
            print("Ошибка API:", res.text)
    except Exception as e:
        print("Ошибка при запросе:", e)

# ==========================================
# API ДЛЯ ФРОНТЕНДА
# ==========================================
@app.get("/api/matches")
def get_matches(sport: str):
    matches = [m for m in state['matches'] if m['sport'] == sport]
    return matches

class BetReq(BaseModel):
    sport: str; match: str; outcome: str; odds: float; stake: float

@app.post("/api/bets")
def api_place(b: BetReq):
    place_bet(b.sport, b.match, b.outcome, b.odds, b.stake)
    return {"ok": True}

@app.post("/api/bets/{bid}/resolve")
def api_resolve(bid: int, won: bool):
    resolve_bet(bid, won)
    return {"ok": True}

@app.get("/api/stats")
def api_stats():
    return get_stats()

# ==========================================
# ИНТЕРФЕЙС (HTML)
# ==========================================
HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SportEdge - Реальные ставки</title><script src="https://cdn.tailwindcss.com"></script><style>body{background:#0f172a;color:#fff;font-family:sans-serif}</style></head>
<body><div class="max-w-4xl mx-auto p-4">
<h1 class="text-2xl font-bold mb-4">🏆 SportEdge (Real Data)</h1>
<div id="content"></div></div>
<script>
async function loadStats(){
  const s = await (await fetch('/api/stats')).json();
  return `<div class="grid grid-cols-2 gap-2 mb-6">
    <div class="bg-slate-800 p-3 rounded"><div class="text-xs text-slate-400">PnL</div><div class="text-xl font-bold ${s.pnl>=0?'text-green-400':'text-red-400'}">${s.pnl} ₽</div></div>
    <div class="bg-slate-800 p-3 rounded"><div class="text-xs text-slate-400">ROI</div><div class="text-xl font-bold ${s.roi>=0?'text-green-400':'text-red-400'}">${s.roi}%</div></div></div>
    <h2 class="text-lg font-bold mb-2">📋 История</h2>
    <div class="mb-6">${s.history.map(h=>`<div class="bg-slate-800 p-3 mb-2 rounded flex justify-between">
      <div><div>${h.match}</div><div class="text-xs text-slate-400">${h.outcome} @ ${h.odds} · ${h.stake}₽</div></div>
      <div>${h.status==='pending'?`<button onclick="resolve(${h.id},true)" class="bg-green-600 px-2 py-1 rounded text-sm">W</button><button onclick="resolve(${h.id},false)" class="bg-red-600 px-2 py-1 rounded text-sm ml-1">L</button>`:h.status==='won'?'✅':'❌'}</div>
    </div>`).join('')}</div>`;
}
async function loadMatches(sport){
  const m = await (await fetch('/api/matches?sport='+sport)).json();
  if(m.length === 0) return `<div class="text-slate-500 mb-4">Нет доступных матчей с Value (или лимит API исчерпан).</div>`;
  return m.map(x=>`<div class="bg-slate-800 p-4 mb-3 rounded border border-slate-700">
    <div class="text-xs text-slate-400 mb-1">${new Date(x.time).toLocaleString()}</div>
    <div class="font-bold mb-2 text-lg">${x.home} — ${x.away}</div>
    ${x.value.map(v=>`<div class="bg-green-900/30 p-2 rounded flex justify-between items-center mt-2 border border-green-700">
      <div><div class="text-green-300 font-bold">${v.outcome.toUpperCase()} @ ${v.odds}</div><div class="text-xs text-slate-400">Edge +${v.edge_pct}%</div></div>
      <button onclick="bet('${x.sport}','${x.home} — ${x.away}','${v.outcome}',${v.odds})" class="bg-green-600 px-3 py-1 rounded text-sm">Ставка</button>
    </div>`).join('')}
  </div>`).join('');
}
async function bet(sport, match, outcome, odds){
  const stake = prompt('Сумма ставки (₽):', '100');
  if(!stake) return;
  await fetch('/api/bets', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({sport, match, outcome, odds, stake:parseFloat(stake)})});
  alert('Ставка добавлена!'); render();
}
async function resolve(id, won){
  await fetch(`/api/bets/${id}/resolve?won=${won}`, {method:'POST'});
  render();
}
async function render(){
  const stats = await loadStats();
  const fb = await loadMatches('football');
  const hc = await loadMatches('hockey');
  document.getElementById('content').innerHTML = stats + 
    `<h2 class="text-lg font-bold mb-2">⚽ Футбол (Real Value)</h2><div class="mb-6">${fb}</div>
     <h2 class="text-lg font-bold mb-2">🏒 Хоккей (Real Value)</h2><div>${hc}</div>`;
}
render();
</script></body></html>"""

@app.get("/")
def index():
    return HTMLResponse(HTML)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
