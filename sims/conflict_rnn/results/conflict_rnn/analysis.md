+++
Title = "Results"
After = ["helpers", "fetch"]
+++

# conflict_rnn results

The recurrent backprop network, trained only on consistent inputs, and tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching). See the search docs in `search.go` and the README of the sim.

The stats are those of the final test of each run (10 runs per job), from the `Test_` columns of the `train_run` results:

* `In83`, `In67`, `In50`, `In33`, `In17`: the probability of choosing an input group with that expected probability, among the trials with a choice of one of the input groups (leaving out blends and intrusions).
* `Mismatch`: 1 - `MatchCos`, the cosine between the output and the closest output pattern, averaged over trials: how noisy (unclean) the output is, without a threshold. It is 0 for a clean output of any group, so it does not count a clean output of a group that is not in the inputs, as from carryover.
* `Intrusion`: the proportion of trials whose output is mostly of groups that are not in the inputs (above a threshold), whether noisy or clean. `IntrusionPrev`: the proportion of intrusions that repeat the intrusion of the previous trial (about 1/3 by chance). `Blend`: the proportion of trials with no clear choice between the two input groups.
* `RepeatPrev`: on tied conflict trials, the probability that the choice repeats the previous one (.5 = no bias).
* `MinorPrevMinor`, `MinorPrevMajor`: the probability of choosing the minority group on unequal conflict trials, after a minority or a majority choice on the previous trial. Equal values mean that the choice does not depend on the previous trial; a higher `MinorPrevMinor` is perseveration.
* `Consist`, `TieConsist`: the consistency of the choice for the same item across its 20 repetitions in a test (1 = always the same choice), for all of the conflict items, and for the tied ones (about .59 = a coin flip).

The data are in the tensorfs directory of the notebook: the sets of jobs in `sets/<name>` and their results in `jobs/<job>/train_run` (from `fetch.md`, or the saved `data` directory), and those of each plot in a directory named for it, with a directory for each line of the plot, which has the values of each run (`Runs`, a row per point), and their `Mean` and standard error (`SEM`). The helper functions are in `helpers.md`, and the plots are saved in this directory as `conflict_rnn_*.png`.

## Choice curves

The choice curves of four conditions, against probability matching (dashed). Without test noise or carryover (`Decay` 1), the network is a strict majority detector. Carryover (`Decay` .5) and test noise (`TestNoise` 3 in both hidden layers, or 8 in `Hidden1` only) make it graded.

```Goal
##
mkdir choice
cd choice
jobs, labels := get("../sets/choice/Jobs"), get("../sets/choice/Label")
Target := [0.17, 0.33, 0.5, 0.67, 0.83]
##
pltChoice := lab.NewPlot(b).SetTitle("Choice curves").SetXLabel("Expected probability").SetYLabel("P(choice | input group)").SetLegendLeft(true)
plots.NewLine(pltChoice, plot.Data{plot.X: Target, plot.Y: Target}).AddLegend("matching").Styler(func(s *plot.Style) {
	s.Line.Color = plot.Gray
	s.Line.Dashes = plot.Dashed
})
##
for i, j := range jobs {
	line(pltChoice, Target, curve(j), string(labels[i]))
}
##
errors.Log(pltChoice.SaveImage(filepath.Join(resDir, "conflict_rnn_choice.png")))
```

## Carryover: grading by perseveration

`Decay` sets how much of the previous trial's activity decays before the next trial (1 = none carries over). Between .5 and .65, the choice is most graded (`In67` about .82), but by repeating the previous choice: on tied conflict trials, the choice repeats the previous one (`RepeatPrev`) on almost every trial from .5 to .85 (.5 = no bias, dashed). The output stays clean (`Mismatch` = 1 - `MatchCos` near 0): its few intrusions are clean repeats of a previous intrusion.

```Goal
##
mkdir decay
cd decay
jobs, decay := get("../sets/decay/Jobs"), get("../sets/decay/Decay")
##
pltDecay := lab.NewPlot(b).SetTitle("Carryover (Decay): repeats").SetXLabel("Decay").SetYLabel("Probability").SetLegendLeft(true).SetLegendBottom(true)
pltDecay.Style.Legend.Position.YOffs.Dp(60)
line(pltDecay, decay, runs(jobs, "In67"), "In67")
line(pltDecay, decay, runs(jobs, "RepeatPrev"), "RepeatPrev")
line(pltDecay, decay, mismatch(jobs), "Mismatch")
refLine(pltDecay, 0.5, "no bias")
errors.Log(pltDecay.SaveImage(filepath.Join(resDir, "conflict_rnn_decay.png")))
```

The minority group is chosen mostly right after a minority choice (`MinorPrevMinor`), and almost never after a majority choice (`MinorPrevMajor`): the graded choice curve comes from perseveration, not from graded evidence. Stronger carryover (below .5) is less graded, and less perseverative.

```Goal
##
mkdir perseveration
cd perseveration
##
pltPersev := lab.NewPlot(b).SetTitle("Carryover (Decay): perseveration").SetXLabel("Decay").SetYLabel("P(minority choice)")
line(pltPersev, decay, runs(jobs, "MinorPrevMinor"), "after minority")
line(pltPersev, decay, runs(jobs, "MinorPrevMajor"), "after majority")
errors.Log(pltPersev.SaveImage(filepath.Join(resDir, "conflict_rnn_perseveration.png")))
```

## Test noise: grading at the cost of a noisy output

`TestNoise` is Gaussian noise added to the net input of the hidden layers on every cycle of settling, in testing only (`Decay` 1). It grades the choice without perseveration, but each level of noise that does so also corrupts the output: `Mismatch` (1 - `MatchCos`, the cosine between the output and the closest output pattern) rises with the grading, before there are many intrusions (whose groups are then random, unlike those of carryover). In `Hidden1` only, with `Hidden2` to clean it up, it takes about twice the noise for the same `In67`, with a cleaner output; in `Hidden2` only, next to the output, it is worse.

```Goal
##
mkdir noise
cd noise
##
pltNoise := lab.NewPlot(b).SetTitle("Test noise").SetXLabel("TestNoise").SetYLabel("Probability")
pltNoise.Style.Legend.Position.YOffs.Dp(150)
for _, set := range []string{"noise_all", "noise_h1"} {
	# jobs, noise := get("../sets/" + set + "/Jobs"), get("../sets/" + set + "/TestNoise")
	line(pltNoise, noise, runs(jobs, "In67"), "In67 "+set)
	line(pltNoise, noise, mismatch(jobs), "Mismatch "+set)
}
errors.Log(pltNoise.SaveImage(filepath.Join(resDir, "conflict_rnn_noise.png")))
```

The tradeoff between the grading of the choice (`In67`, with matching at .67, dashed) and the noise of the output (`Mismatch`), across the levels of test noise (each point is a level of noise, from 0 at the top left):

```Goal
##
mkdir tradeoff
cd tradeoff
##
pltTrade := lab.NewPlot(b).SetTitle("Grading vs. output noise (test noise)").SetXLabel("Mismatch (1 - MatchCos)").SetYLabel("In67")
for _, set := range []string{"noise_all", "noise_h1", "noise_h2"} {
	tradeoff(pltTrade, # get("../sets/" + set + "/Jobs") #, set)
}
refLine(pltTrade, 0.67, "")
errors.Log(pltTrade.SaveImage(filepath.Join(resDir, "conflict_rnn_tradeoff.png")))
```

## History dependence

The probability of a minority choice after a minority or a majority choice on the previous trial. Carryover makes the choice depend on the previous one (perseveration); test noise does not.

```Goal
##
mkdir history
cd history
jobs, labels := get("../sets/history/Jobs"), get("../sets/history/Label")
##
pltHist := lab.NewPlot(b).SetTitle("History dependence").SetYLabel("P(minority choice)")
pltHist.NominalX(tensor.AsStringSlice(labels)...)
pltHist.Style.XAxis.Rotation = -45
bars(pltHist, runs(jobs, "MinorPrevMinor"), "MinorPrevMinor", -0.2)
bars(pltHist, runs(jobs, "MinorPrevMajor"), "MinorPrevMajor", 0.2)
errors.Log(pltHist.SaveImage(filepath.Join(resDir, "conflict_rnn_history.png")))
```
