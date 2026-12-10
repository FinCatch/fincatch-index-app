# FinCatch Index

Build and run your own US stock index on [FinCatch](https://fincatch.io) data, on your own computer.
All you need is a FinCatch API key. An LLM key is optional: add one and an agent analyst reads each
company's FinCatch evidence, writes a memo, and ranks the candidates as a committee.

## Install
```bash
brew install fincatch/tap/fincatch-index
fci install-app        # adds FinCatch Index.app to ~/Applications
```
Then open **FinCatch Index** from Launchpad, Spotlight or the Dock. The first screen asks for your FinCatch key.
`fci app` opens the same window from the terminal, and `fci ui` opens it in a browser tab instead (also on Linux).

## What it does
Each index you build:
1. **Picks candidates** from FinCatch each month. Choose one of four universes:
   - **Big-Cap:** the 40 largest US companies
   - **News lenses:** tone leaders, tone improvers and the most covered companies
   - **News screen:** the top FinCatch event sentiment
   - **Your watchlist:** your own 2 to 100 tickers, ranked and sized by the agent
2. **Ranks them.**
   - Without an LLM, it uses the universe's own order: size for Big-Cap, FinCatch's signal for the news universes.
   - With one, an agent analyst reads each company's FinCatch evidence (events, earnings calls, KPIs) and writes a memo, and an agent committee ranks the candidates.
3. **Sizes the top names** with a mean-variance optimizer inside your limits:
   - a cap per name and a cap per sector
   - optionally, a beta band against the S&P 500 and a cap on semiconductor exposure
4. **Maintains itself every trading day.**
   - It marks to market and reviews new FinCatch events for every holding, including news at their customers and suppliers.
   - It sells a name when the evidence turns against it and replaces it with the next-ranked candidate.
   - It rebalances at the start of each month.

Every trade is recorded with its reason. The app shows the index's value against SPY and QQQ, its holdings with the reasoning behind each one, and every adjustment.

This is a paper index for research. It places no orders and is not investment advice.

## Run it automatically
```bash
brew services start fincatch-index     # brings your indices up to date every 2 hours; safe at any time
brew services stop fincatch-index
```
Each run processes only completed US sessions it hasn't processed yet. A laptop that was asleep catches up on the next run, and an index never trades on an intraday price.

## LLM providers
Set these in the app under **Settings**, or run `fci setup` in the terminal.

| Provider | Key | Default model |
|---|---|---|
| None | none | FinCatch data only |
| Google Gemini | `GOOGLE_API_KEY` | `gemini-3.1-flash-lite` |
| Anthropic Claude | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| OpenAI-compatible: OpenAI, OpenRouter, DeepSeek, Groq, or a local Ollama / LM Studio | `OPENAI_API_KEY` (optional for a local server) | set the model and base URL |

A monthly rebalance writes one memo per candidate, which is about 40 LLM calls per index. Daily reviews call the LLM only for holdings with material new events.

## Commands
| Command | What it does |
|---|---|
| `fci install-app` | Add FinCatch Index.app to ~/Applications |
| `fci app` | The app in its own window (macOS) |
| `fci ui [--port 8765]` | The app in a browser tab |
| `fci setup` | Set keys in the terminal |
| `fci daily` | Bring every index up to date now |
| `fci status` | Where your data lives, which keys are set |
| `fci fcsl usage` | Your FinCatch quota |

## Your data
Your keys go in an owner-only `.env` file. Your index history stays on your computer:
- macOS: `~/Library/Application Support/FinCatch Index`
- Linux: `~/.local/share/fincatch-index`
- set `FCI_HOME` to use another folder

Upgrading or uninstalling the app leaves this folder in place. The app runs a small server on `127.0.0.1`. It only answers this computer, and only requests from its own page.

## License
MIT. See [LICENSE](LICENSE).
