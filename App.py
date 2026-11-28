import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from datetime import datetime
import sqlite3

def score_matrix(lh, la, rho=-0.05, max_goals=10):
    i = np.arange(0, max_goals + 1)
    I, J = np.meshgrid(i, i, indexing="ij")
    probs = poisson.pmf(I, lh) * poisson.pmf(J, la)
    tau = np.ones_like(probs)
    tau[0, 0] = 1 - lh * la * rho
    tau[0, 1] = 1 + lh * rho
    tau[1, 0] = 1 + la * rho
    tau[1, 1] = 1 - rho
    probs = probs * tau
    return probs / probs.sum()

def outcomes_1x2(m):
    return {"home": float(np.tril(m, -1).sum()), "draw": float(np.trace(m)), "away": float(np.triu(m, 1).sum())}

def totals(m, line=2.5):
    n = m.shape[0]
    grid = np.add.outer(np.arange(n), np.arange(n))
    return {"over": float(m[grid > line].sum()), "under": float(m[grid < line].sum())}

def devig(odds):
    raw = {k: 1.0 / v for k, v in odds.items()}
    s = sum(raw.values())
    return {k: v / s for k, v in raw.items()}

def book_margin(odds):
    return sum(1.0 / v for v in odds.values()) - 1.0

def find_value(model_probs, book_odds, min_edge=0.03):
    fair = devig(book_odds)
    bets = []
    for out in model_probs:
        if out in book_odds:
            p, o = model_probs[out], book_odds[out]
            edge = p * o - 1.0
            if edge >= min_edge:
                bets.append({"outcome": out, "model_prob": round(p, 4), "odds": round(o, 2), "edge_pct": round(edge * 100, 2)})
    return sorted(bets, key=lambda x: -x["edge_pct"])

class FootballModel:
    def fit(self, df):
        allg = pd.concat([df.assign(team=df["home"], s=df["home_goals"], c=df["away_goals"]), df.assign(team=df["away"], s=df["away_goals"], c=df["home_goals"])])
        self.lm = allg["s"].mean()
        self.ha = df["home_goals"].mean() / max(df["away_goals"].mean(), 0.1)
        self.att, self.df = {}, {}
        for t, g in allg.groupby("team"):
            n = len(g)
            self.att[t] = (g["s"].mean() * n + self.lm * 8) / (n + 8)
            self.df[t] = (g["c"].mean() * n + self.lm * 8) / (n + 8)
        return self
    def predict(self, h, a, line=2.5):
        lh = self.att[h] * self.df[a] / self.lm * self.ha
        la = self.att[a] * self.df[h] / self.lm
        m = score_matrix(lh, la)
        return {"probabilities": outcomes_1x2(m), "totals": totals(m, line), "total_line": line}

class HockeyModel:
    def fit(self, df):
        rows = pd.concat([df.assign(team=df["home"], g=df["home_goals"], c=df["away_goals"]), df.assign(team=df["away"], g=df["away_goals"], c=df["home_goals"])])
        self.off = rows.groupby("team")["g"].mean().to_dict()
        self.de = rows.groupby("team")["c"].mean().to_dict()
        feats, labels = [], []
        for _, r in df.iterrows():
            feats.append([self.off.get(r["home"], 3)/3 - self.off.get(r["away"], 3)/3, self.de.get(r["away"], 3)/3 - self.de.get(r["home"], 3)/3, 0])
            labels.append(1 if r["home_goals"] > r["away_goals"] else 0)
        self.clf = CalibratedClassifierCV(LogisticRegression(max_iter=500), cv=2).fit(np.array(feats), np.array(labels))
        return self
    def predict(self, h, a, line=5.5):
        x = np.array([[self.off.get(h, 3)/3 - self.off.get(a, 3)/3, self.de.get(a, 3)/3 - self.de.get(h, 3)/3, 0]])
        ph = float(self.clf.predict_proba(x)[0, 1])
        return {"probabilities": {"home": ph, "away": 1-ph}, "totals": {"over": 0.5, "under": 0.5}, "total_line": line}

def get_demo_data(sport):
    np.random.seed(42 if sport == "football" else 7)
    teams = [f"{'FC' if sport=='football' else 'HC'}_{i:02d}" for i in range(16)]
    rows = []
    for i in range(300):
        h, a = np.random.choice(teams, 2, replace=False)
        hg = np.random.poisson(1.5 if sport=="football" else 3)
        ag = np.random.poisson(1.2 if sport=="football" else 2.8)
        if sport == "hockey" and hg == ag: hg += 1
        rows.append({"home": h, "away": a, "home_goals": hg, "away_goals": ag})
    df = pd.DataFrame(rows)
    odds = pd.DataFrame([{
        "oh": round(np.random.uniform(1.5, 4.5), 2),
        "od": round(np.random.uniform(2.8, 5.0), 2) if sport=="football" else 0,
        "oa": round(np.random.uniform(1.5, 4.5), 2)
    } for _ in range(20)])
    return df, odds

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

app = FastAPI()
init_db()
state = {}

@app.on_event("startup")
def startup():
    print("Обучение моделей...")
    df_f, _ = get_demo_data("football")
    state['fb'] = FootballModel().fit(df_f)
    df_h, _ = get_demo_data("hockey")
    state['hc'] = HockeyModel().fit(df_h)
    state['fb_odds'] = get_demo_data("football")[1]
    state['hc_odds'] = get_demo_data("hockey")[1]
    print("Готово!")

@app.get("/api/matches")
def get_matches(sport: str):
    model = state['fb'] if sport == 'football' else state['hc']
    odds = state['fb_odds'] if sport == 'football' else state['hc_odds']
    res = []
    for i in range(10):
        h, a = f"{'FC' if sport=='football' else 'HC'}_{i:02d}", f"{'FC' if sport=='football' else 'HC'}_{15-i:02d}"
        pred = model.predict(h, a)
        book = {"home": odds.iloc[i]['oh'], "away": odds.iloc[i]['oa']}
        if sport == 'football': book['draw'] = odds.iloc[i]['od']
        res.append({"id": i, "sport": sport, "home": h, "away": a, "probabilities": pred["probabilities"], "odds": book, "margin": round(book_margin(book)*100, 2), "value": find_value(pred["probabilities"], book)})
    return res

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

HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SportEdge</title><script src="https://cdn.tailwindcss.com"></script><style>body{background:#0f172a;color:#fff;font-family:sans-serif}</style></head>
<body><div class="max-w-4xl mx-auto p-4">
<h1 class="text-2xl font-bold mb-4">🏆 SportEdge</h1>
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
  return m.map(x=>`<div class="bg-slate-800 p-4 mb-3 rounded">
    <div class="font-bold mb-2">${x.home} — ${x.away}</div>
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
    `<h2 class="text-lg font-bold mb-2">⚽ Футбол (Value)</h2><div class="mb-6">${fb}</div>
     <h2 class="text-lg font-bold mb-2">🏒 Хоккей (Value)</h2><div>${hc}</div>`;
}
render();
</script></body></html>"""

@app.get("/")
def index():
    return HTMLResponse(HTML)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
