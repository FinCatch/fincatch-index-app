# FinCatch Portfolio Builder

Build and run your own rules-based US stock portfolios on [FinCatch](https://fincatch.io) evidence, on your own
computer. All you need is a FinCatch API key. An LLM key is optional: add one and an agent analyst reads each
company's FinCatch evidence, writes a memo, and ranks the candidates as a committee.

(Formerly the FinCatch Index app. Your portfolios, keys and history carry over when you update.)

## Install
**Windows 10 or 11:** download [FinCatch-Portfolio-Builder-Setup.exe](https://github.com/FinCatch/fincatch-portfolio-builder/releases/latest/download/FinCatch-Portfolio-Builder-Setup.exe)
and open it. It installs for your user only, with no admin prompt. The installer isn't code-signed yet, so Windows
may say "Windows protected your PC": click **More info**, then **Run anyway**.

**macOS**, with [Homebrew](https://brew.sh):
```bash
brew install fincatch/tap/fincatch-index
fci install-app        # adds FinCatch Portfolio Builder.app to ~/Applications
```
Then open **FinCatch Portfolio Builder** from Launchpad, Spotlight or the Dock. The first screen asks for your FinCatch key.
`fci app` opens the same window from the terminal, and `fci ui` opens it in a browser tab instead (also on Linux).

The app tells you when a new version is out and installs it in one click (Settings > App updates can do it automatically).

## What it does
Each portfolio you build:
1. **Picks candidates** from FinCatch. Choose one of four universes:
   - **US large caps:** the 40 largest US companies
   - **News catalysts:** tone leaders, tone improvers and the most covered companies
   - **Sentiment leaders:** the top FinCatch event sentiment
   - **Your watchlist:** your own 2 to 100 tickers, ranked and sized by the agent
2. **Researches and ranks them.**
   - Without an LLM, it uses the universe's own order: size for large caps, FinCatch's signal for the news universes.
   - With one, an agent analyst reads each company's FinCatch evidence (events, earnings calls, operating updates)
     and writes a memo, and an agent committee ranks the candidates.
   - **Research depth:** Full, or Light for small FinCatch plans (fewer candidates, half the calls per company).
3. **Sizes the top names** with a mean-variance optimizer inside your limits: a cap per name and per sector, and
   optionally a beta band against the S&P 500 and a cap on semiconductor exposure. Config > Advanced sets those
   numbers, the smallest position, cash kept back, turnover, and how readily bad news sells a holding.
4. **Maintains itself every trading day.**
   - It marks to market and reviews new FinCatch events for every holding, including news at their customers and suppliers.
   - It sells a name when the evidence turns against it and replaces it with the next-ranked candidate.
   - It rebalances weekly, monthly or quarterly, or now with **Rebalance now**.
   - It stays within your FinCatch plan's limits: calls are paced to the plan, and a rebuild that doesn't fit today's
     allowance waits for the next update.

Every trade is recorded with its reason. The app shows each portfolio's value against SPY and a second benchmark
chosen for it (the Nasdaq-100, a sector ETF, the equal-weight S&P 500 and so on), its holdings with the reasoning
behind each one, and every adjustment.

**Interactive Brokers (optional):** with IB Gateway or TWS running on your computer, the app compares a portfolio
with your IBKR account and can send its rebalance to a **paper** account as market-on-close orders after you review
them. Live accounts are read-only. The app never sees your IBKR password.

Portfolios are tracked on paper for research. Nothing here is investment advice.

## Run it automatically (macOS)
```bash
brew services start fincatch-index     # brings your portfolios up to date every 2 hours; safe at any time
brew services stop fincatch-index
```
Each run processes only completed US sessions it hasn't processed yet. A laptop that was asleep catches up on the
next run, and a portfolio never trades on an intraday price.

## LLM providers
Set these in the app under **Settings**, or run `fci setup` in the terminal.

| Provider | Key | Default model |
|---|---|---|
| None | none | FinCatch data only |
| Google Gemini | `GOOGLE_API_KEY` | `gemini-3.1-flash-lite` |
| Anthropic Claude | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| OpenAI-compatible: OpenAI, OpenRouter, DeepSeek, Groq, or a local Ollama / LM Studio | `OPENAI_API_KEY` (optional for a local server) | set the model and base URL |

A monthly rebalance writes one memo per candidate, which is about 40 LLM calls per portfolio (20 at Light depth).
Daily reviews call the LLM only for holdings with material new events.

## Commands
| Command | What it does |
|---|---|
| `fci install-app` | Add FinCatch Portfolio Builder.app to ~/Applications |
| `fci app` | The app in its own window (macOS) |
| `fci ui [--port 8765]` | The app in a browser tab |
| `fci setup` | Set keys in the terminal |
| `fci daily` | Bring every portfolio up to date now |
| `fci status` | Where your data lives, which keys are set |
| `fci fcsl usage` | Your FinCatch quota |

## Your data
Your keys go in an owner-only `.env` file. Your portfolio history stays on your computer (the folder keeps the
app's earlier name, so nothing moves when you update):
- macOS: `~/Library/Application Support/FinCatch Index`
- Windows: `%LOCALAPPDATA%\FinCatch Index`
- Linux: `~/.local/share/fincatch-index`
- set `FCI_HOME` to use another folder

Upgrading or uninstalling the app leaves this folder in place. The app runs a small server on `127.0.0.1`. It only
answers this computer, and only requests from its own page.

## License
MIT. See [LICENSE](LICENSE).
