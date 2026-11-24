# The app in use: narration

The first of three recordings of the app in use, right after the flowchart: `recordings/play-road.mp4`, played
full screen; [play-robber.md](play-robber.md) and [prompt-injection.md](prompt-injection.md) follow. Each
"## Clip A-B" section below plays the recording from A to B seconds while it is read, at the recording's own pace;
when the words run longer, the stretch's last frame holds until the next section, and when they run shorter, the
stretch plays faster to fit (build.py prints by how much). The gap between 14.6 and 16.8 s is cut: the pointer rests
beside White's mark there. In the PDF, the recording is one page, `slides/play-road.html`: the recording at
build.py's STILLS seconds. Over all three recordings, in the video and the PDF, build.py lays a banner along the top
(`slides/demo-banner.html`, as `out/demo-banner.png`): where to try the app, https://catan-agent.onrender.com,
and the password its page asks for. It sits in the empty middle of the app's top bar.

`python presentation/record_demo.py play-road` makes the recording (a few cents a take; `--offline` tries it for
free), and `recordings/play-road.json` has the take's moments, found from the video's frames for this take. It
starts the app mid-game (`play --teams --seed 9 --from-turn 40`, with check-ins off, so you speak first) and uses it
like a person in headless Chrome. The moments the sections are cut at, in this take: the pointer reaches the chat
box at 2.0 s; typing 3.3-9.0 s; Enter at 9.3 s; White thinking 9.3-12.2 s (its 9 s, sped up), the tool names
changing; its answer, its marks and the Confirm card at 12.2 s; the pointer moves to White's mark 13.3-14.5 s and
rests there to 16.9 s, moves to Confirm 16.9-17.75 s, and clicks at 18.05 s; the road is built at 18.47 s, and
the turn passes to Blue at 18.67 s. White's answers differ from take to take (another take chose the settlement),
so a new take needs these times found again.

What White says in this take: "Road 0-1 takes Longest Road immediately, giving you +2 VP and bringing you to 4. I
proposed it and marked spots 0/1; settlement cannot follow because the road consumes your only wood." Red's hand
before the road: 1 wood, 3 brick, 1 sheep, 3 wheat, 1 ore, so a road (wood and brick) or a settlement (wood, brick,
sheep and wheat), not both. Red's road was 4 long and the others' at most 3, so a fifth piece gives Red the longest
road, worth 2 points.

The narration for the 3-minute talk, read in one take with the others:

## Clip 0-9.6: You ask the agent

Here's the app, mid-game. You have two points, and you just rolled a nine. You ask the agent what gets you the most
points this turn, and to set it up for you.

## Clip 9.6-12.15: The agent calls its tools

The agent calls tools that check your cards, where you can build, and who's closest to winning,

## Clip 12.15-13.3: The agent's answer

and finds a road that wins you the Longest Road bonus, worth two points. You can't also build a settlement: the road
uses your only wood.

## Clip 13.3-14.6: Its mark on the board

It marks the road on the board,

## Clip 16.8-18.0: The Confirm button

and proposes it, with a Confirm button: nothing is played until you press it.

## Clip 18.0-18.75: You confirm

You press it, the road is built, and you jump from two points to four.
