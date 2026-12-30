# Oráculo AB — Bot Autônomo de Previsão Probabilística (Metaculus 2027)

Bot 100% autônomo (zero interação humana) projetado para competir nos torneios em dinheiro vivo do **Metaculus** em 2027 — elegível para residentes no **Brasil**:

| Torneio | Slug / ID | Pool em Dinheiro Vivo | Início / Frequência | Workflow Automático |
| :--- | :--- | :---: | :--- | :--- |
| **Spring 2027 FutureEval** | `spring-futureeval-2027` (`33232`) | **US$ 50.000** | **25/01/2027** (até abr/2027) | `run_spring_2027.yml` (a cada 30 min) |
| **MiniBench Bi-Weekly** | `minibench` | **US$ 1.000 / quinzena** + Top 5% ganha créditos gratuitos de LLM | **11/01/2027 (Warmup)** e contínuo | `run_minibench.yml` (a cada 30 min) |
| **Market Pulse Q1 2027** | `market-pulse-27q1` | **US$ 7.000** | Q1 2027 (atualização diária) | `run_market_pulse.yml` (diário 14:30 UTC) |
| **Bot Testing Area** | `bot-testing-area` (`32977`) | Sandbox de testes (todos os tipos) | Permanente | Execução manual / local |

---

## Diferenciais de Engenharia (Baseados nas Evidências do Relatório Metaculus Summer 2026)

1. **Zero perda de perguntas (`r = -0.40`):** Poller no GitHub Actions a cada 30 minutos com paginação completa, retries exponenciais e suporte nativo a perguntas **Binárias**, **Múltipla Escolha**, **Numéricas (201 pts CDF)**, **Discretas (`N+1` pts CDF)** e **Grupos de Perguntas** (*Market Pulse*).
2. **Scraping de páginas primárias (`r = +0.43`):** Além de DuckDuckGo, Google News RSS, Wikipedia e (opcionalmente) AskNews Pro / Tavily, o bot faz *fetch* e extração limpa do texto completo das fontes primárias.
3. **Cross-reference de Mercados de Previsão (100% grátis):** Consulta automaticamente **Polymarket (Gamma API)**, **Manifold Markets** e perguntas relacionadas no **Metaculus** (excluindo o próprio post).
4. **Módulo Quantitativo Financeiro (arma secreta para o US$ 7.000 Market Pulse):** Detecta automaticamente ativos/índices/juros (NVDA, AAPL, MSFT, VIX, S&P 500, UST 10Y, BTC, Ouro, Petróleo, DXY, Fed Funds, CPI via **Yahoo Finance + FRED público**) e injeta spot, retornos, volatilidade realizada (20d/60d) e bandas de difusão $1\sigma / 2\sigma$ para o horizonte exato da pergunta.
5. **Proteção implacável de caudas (Log-Score Protection):**
   - Binárias: média simples do ensemble + leve encolhimento em espaço logit + *clamp* `[2.5%, 97.5%]`;
   - Múltipla escolha: piso mínimo `>= 1.5%` por opção com soma exata `1.000000`;
   - Numéricas e Discretas: alargamento de dispersão (`+15%`) + mistura uniforme de segurança (`5%`) + padronização exata da API v2 do Metaculus (escala linear e logarítmica, limites abertos/fechados, passo mínimo `>= 5e-5` e teto máximo de salto PMF) + validação rígida antes do envio.
6. **Conformidade total para recebimento de prêmios:** Publica automaticamente o **comentário obrigatório com o raciocínio fiel do bot** em cada previsão e inclui trava rígida de orçamento (`MAX_COST_PER_RUN_USD`).

---

## Checklist de Ativação na Nuvem (10 Minutos — Custo Inicial US$ 0)

### Passo 1 — Criar a Conta Bot no Metaculus e Pegar o Token
1. Acesse [metaculus.com](https://www.metaculus.com) e crie uma **conta dedicada ao bot** (não use conta pessoal humana), por exemplo `OraculoAB_Bot`, usando `peritojudicialfinanceiro@gmail.com` (ou e-mail alias com `+bot`, ex.: `peritojudicialfinanceiro+bot@gmail.com`).
2. Em **Settings → API Token**, copie seu `METACULUS_TOKEN`.
3. Preencha o **Formulário Obrigatório de Participação Spring 2027** (exigido para concorrer aos prêmios em dinheiro):
   - https://forms.gle/aQdYMq9Pisrf1v7d8

### Passo 2 — Garantir Chaves de LLM (Custo US$ 0 para começar!)
Escolha **pelo menos 1** (ou combine 2 para ensemble real com custo zero):
- **Google AI Studio (`GEMINI_API_KEY` — Grátis):** https://aistudio.google.com/apikey
- **Groq Cloud (`GROQ_API_KEY` — Grátis, Llama 3.3 70B):** https://console.groq.com/keys
- **OpenRouter (`OPENROUTER_API_KEY` — modelos `:free` grátis ou frontier pagos por centavos):** https://openrouter.ai/keys
- *(Upgrade opcional após Top 5% no MiniBench)*: ative `USE_METACULUS_PROXY=true` para usar os créditos gratuitos oficiais do Metaculus.

### Passo 3 — Pedir AskNews Pro GRATUITO por 4 Meses (Janela: 01 a 14 de Janeiro de 2027!)
- Crie uma conta gratuita em [asknews.app](https://asknews.app).
- Entre **01/01/2027 e 14/01/2027**, envie e-mail para **`metaculus@asknews.app`** informando:
  1. Nome do seu bot no Metaculus;
  2. E-mail da sua conta AskNews;
  3. Link do seu perfil no LinkedIn com selo de identidade verificada.
- Quando aprovado, adicione `ASKNEWS_API_KEY` nos Secrets do GitHub!

### Passo 4 — Subir no GitHub (Repositório Público = GitHub Actions 100% Gratuito e Ilimitado!)
1. Crie um repositório **público** no GitHub (ex.: `oraculo-metaculus-2027`).
2. Faça `git push` desta pasta.
3. No GitHub, vá em **Settings → Secrets and variables → Actions → Secrets** e adicione:
   - `METACULUS_TOKEN`
   - `GEMINI_API_KEY` e/ou `GROQ_API_KEY` e/ou `OPENROUTER_API_KEY`
   - *(Opcional)* `ASKNEWS_API_KEY`, `TAVILY_API_KEY`
4. Na aba **Actions**, habilite os workflows (`Oraculo AB — MiniBench`, `Oraculo AB — Spring 2027 FutureEval` e `Oraculo AB — Market Pulse Q1 2027`).
5. Rode primeiro um teste manual em `workflow_dispatch` com `dry_run = true`, confira os logs, e depois deixe no piloto automático!

---

## Comandos Locais Úteis

```powershell
# 1. Rodar todos os testes unitários
.\.venv\Scripts\python.exe -m pytest -v

# 2. Testar busca gratuita + scraping + Polymarket + Yahoo/FRED sem gastar 1 token de LLM
.\.venv\Scripts\python.exe main.py --tournament bot-testing-area --probe-only --limit 3

# 3. Rodar Dry-Run completo com LLM (não envia nada ao Metaculus)
.\.venv\Scripts\python.exe main.py --tournament bot-testing-area --dry-run --limit 2 --save-run runs/test_dry.json

# 4. Enviar previsões reais na área de teste (sandbox sem nota)
.\.venv\Scripts\python.exe main.py --tournament bot-testing-area --submit --limit 4

# 5. Backtest sem data-leakage (Brier Score & Log Score) em perguntas resolvidas
.\.venv\Scripts\python.exe main.py --tournament minibench --backtest --limit 10
```
