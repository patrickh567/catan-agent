# Narration

The build reads each slide's narration from here: the text under each "## Slide" heading, in order. Edit the words
and run `python presentation/build.py`; only slides whose text changed are voiced again.

## Slide 1: Title

Meet the Adaptive Catan Strategy Agent: a language model that plays Settlers of Catan as a teammate, in
two-versus-two games against computer opponents.

## Slide 2: The problem

Every turn in Catan is a small plan: what to trade, what to build, and where to move the robber. Much of the game
is hidden: the dice, and the other players' cards. And in two versus two, you also work with a partner, who might
be a person asking you for help. So our question is: does an agent that analyzes the board with tools before it
acts play better than a single, plain call to a language model?
