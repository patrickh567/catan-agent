# Problem slide: narration

This is `slides/problem.html`, the requirement "Why the problem matters (who has it, how often, what it costs them
today)". Its three points use the requirement's own words. The card on the right makes the cost concrete: what one
game leaves you with today, and what you can do with an agent teammate that you couldn't otherwise. It builds up in
three steps while the narration below plays, one step per section. Open it with `?step=1` to `?step=3` to see each
step, or no query for the finished slide.

Where the facts come from:
- **Over 45 million copies sold:** Catan's own site (catan.com), early 2025. Germany's Federal Foreign Office says
  50 million, so 45 million is the safe figure.
- **1–2 hour game:** the base game's box says 60–120 minutes.
- **About 23 decisions per player in a game:** Patrick's bot-only test games on `model-options` (its README: the
  LLM player made about 23 decisions a game at 10 points to win, 14 at 6). A decision is each time the player is
  asked to act: its turn, a robber move, a discard and so on.
- **Today's help:** game bots (like Catanatron's) see the board but can't talk; chatbots talk but only see what
  you type.
- **With an agent teammate:** what the 2v2 chat partner does on this branch. It answers questions about any move,
  checks plans against the player's cards (analyze_actions) and puts them on a Confirm card, offers included, and
  keeps a shared plan. In our 2v2 game the teammates trade only with each other (offers), as the rules prompt says.
  There's no post-game review, so the slide says "whenever you ask", not "after the game".
- No user study, so the slide makes no claims about how often players lose or quit. It stays general (no ports,
  robber or card costs) because the audience may not know Catan; the overview slide before it sets the context.

`python presentation/build.py --slides problem` renders each step to `out/problem-step<N>.png` and the finished slide to
`out/problem.png`, and prints each step's word count and an estimated length. It makes no API calls.

## Step 1: Who has it

Catan has sold over 45 million copies, and you learn it by playing. But playing takes other people, because
trading and talking with them is the heart of the game. Without a table of players who know it, you learn slowly,
by losing.

## Step 2: How often

It comes up every turn: about 23 decisions a game, from what to build to what to trade, and with whom.

## Step 3: What it costs today

Today, an hour or two of play can leave you with a loss and no idea why, builds you missed by one trade, and no
game at all unless three friends are free. Game bots don't talk, and chatbots can't see your board. An agent
teammate explains any move, checks plans against your cards, and plans and trades with you whenever you want to
play.
