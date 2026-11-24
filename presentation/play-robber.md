# The robber, in the app: narration

The second of three recordings of the app in use, after [play-road.md](play-road.md): `recordings/play-robber.mp4`,
played full screen. Each "## Clip A-B" section below plays the recording from A to B seconds while it is read, at
the recording's own pace; when the words run longer, the stretch's last frame holds until the next section, and when
they run shorter, the stretch plays faster to fit (build.py prints by how much). The gap between 13.5 and 15.8 s is
cut: the pointer rests beside White's mark there. In the PDF it's one page, `slides/play-robber.html`: the
recording at build.py's STILLS seconds.

`python presentation/record_demo.py play-robber` made it (a few cents a take; `--offline` tries it for free): the
app mid-game (`play --teams --seed 20 --from-turn 26`, check-ins off). On turn 27 Red rolls a 7 holding 6 cards, so
it doesn't discard and only has to move the robber. Points: Red 3, White 4, Blue 2, Orange 4; cards: Blue 1, Orange
6. `recordings/play-robber.json` has the take's moments; the ones the sections are cut at: Enter at 7.9 s; White
thinking 7.9-11.5 s (its 8 s, sped up); its answer, its mark and the Confirm card at 11.6 s; the pointer moves to
the mark 12.4-13.5 s and rests there to 15.8 s, moves to Confirm 15.9-16.8 s and clicks at about 16.95 s; the
robber moves at 17.67 s, and the turn passes at 18.03 s.

What White says in this take: "Put it on H and steal from Orange. H blocks their city's brick production (6 pips)
and doesn't block either of us; you have no affordable build afterward, so the proposal ends the turn." Its card:
robber@H:steal_orange, then end_turn: tile H is brick 10, where Orange has a city and Blue a settlement. Red stole a
wheat. (The offline stand-in, which picks moves by simple rules, proposed robbing White instead, and the app's code
checks refused it: "this blocks your partner's production; this steals from your partner".)

The narration for the talk, read in one take with the others:

## Clip 0-8.2: You ask where to put the robber

In another game, you've rolled a seven, so you have to move the robber: it stops a tile from producing, and lets you
take a card from a player next to it. You ask the agent where to put it, and to set it up.

## Clip 8.2-11.5: The agent calls its tools

The agent checks who's closest to winning, where the robber would hurt them most, and what you can build,

## Clip 11.5-12.4: The agent's answer

and answers: put it on tile H, and steal from the leading opponent. That blocks the brick from their city, without
blocking either of you.

## Clip 12.4-13.5: Its mark on the board

It marks the tile,

## Clip 15.8-16.9: The proposed move

and proposes the move.

## Clip 16.9-17.95: You confirm

You press Confirm: the robber moves to H, and you steal one of their cards.
