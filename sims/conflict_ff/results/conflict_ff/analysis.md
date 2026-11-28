+++
Title = "Results"
After = ["helpers", "fetch"]
+++

# conflict_ff results

The feedforward backprop network, trained only on consistent inputs, and tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching). Being feedforward, it has no carryover from one trial to the next. See `search.go` and the README of the sim.

The stats are those of the final test of each run (10 runs per job), from the `Test_` columns of the `train_run` results:

* `In83`, `In67`, `In50`, `In33`, `In17`: the probability of choosing an input group with that expected probability, among the trials with a choice of one of the input groups (leaving out blends and intrusions).
* `Mismatch`: 1 - `MatchCos`, the cosine between the output and the closest output pattern, averaged over trials: how noisy (unclean) the output is, without a threshold. It is 0 for a clean output of any group, so it does not count a clean output of a group that is not in the inputs.
* `Intrusion`: the proportion of trials whose output is mostly of groups that are not in the inputs (above a threshold), whether noisy or clean. `IntrusionPrev`: the proportion of intrusions that repeat the intrusion of the previous trial (about 1/3 by chance). `Blend`: the proportion of trials with no clear choice between the two input groups.
* `MinorPrevMinor`, `MinorPrevMajor`: the probability of choosing the minority group on unequal conflict trials, after a minority or a majority choice on the previous trial. Equal values mean that the choice does not depend on the previous trial; a higher `MinorPrevMinor` is perseveration.
* `Consist`, `TieConsist`: the consistency of the choice for the same item across its 20 repetitions in a test (1 = always the same choice), for all of the conflict items, and for the tied ones (about .59 = a coin flip).

The data are in the tensorfs directory of the notebook: the sets of jobs in `sets/<name>` and their results in `jobs/<job>/train_run` (from `fetch.md`, or the saved `data` directory), and those of each plot in a directory named for it, with a directory for each line of the plot, which has the values of each run (`Runs`, a row per point), and their `Mean` and standard error (`SEM`). The helper functions are in `helpers.md`, and the plots are saved in this directory as `conflict_ff_*.png`.

## Choice curves

The choice curves of the base network and of test dropout, against probability matching (dashed). The base network is a strict majority detector; test dropout grades the choice only at high levels (.8 to .9).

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
errors.Log(pltChoice.SaveImage(filepath.Join(resDir, "conflict_ff_choice.png")))
```

## Test dropout: grading at the cost of a noisy output

Across the levels of test dropout, the choice becomes graded (`In67` toward .67) only as the output gets noisier (`Mismatch`, from .05 without dropout, as the outputs of the network are graded, to .26 at .9) and the network fails on the consistent items (`P100`, the probability of choosing the group of a consistent input). `Consist` shows that the choice for the same item varies across its repetitions. Its intrusions (36% at .9) are random (`IntrusionPrev` about 1/3).

```Goal
##
mkdir dropout
cd dropout
jobs, dropout := get("../sets/dropout/Jobs"), get("../sets/dropout/TestDropout")
##
pltDrop := lab.NewPlot(b).SetTitle("Test dropout").SetXLabel("TestDropout").SetYLabel("Probability").SetLegendLeft(true)
pltDrop.Style.Legend.Position.YOffs.Dp(250)
for _, st := range []string{"In67", "P100", "Consist"} {
	line(pltDrop, dropout, runs(jobs, st), st)
}
line(pltDrop, dropout, mismatch(jobs), "Mismatch")
errors.Log(pltDrop.SaveImage(filepath.Join(resDir, "conflict_ff_dropout.png")))
```

The tradeoff between the grading of the choice (`In67`, with matching at .67, dashed) and the noise of the output (`Mismatch`): across the levels of test dropout, and across hidden layer sizes with test dropout .8 (15, the base size, down to 5 units). Smaller hidden layers move the network along the same curve.

```Goal
##
mkdir tradeoff
cd tradeoff
##
pltTrade := lab.NewPlot(b).SetTitle("Grading vs. output noise").SetXLabel("Mismatch (1 - MatchCos)").SetYLabel("In67")
tradeoff(pltTrade, # get("../sets/dropout/Jobs") #, "TestDropout")
tradeoff(pltTrade, # get("../sets/hidden/Jobs") #, "HiddenSize, TestDropout .8")
refLine(pltTrade, 0.67, "")
errors.Log(pltTrade.SaveImage(filepath.Join(resDir, "conflict_ff_tradeoff.png")))
```

## Noise: only the ties

`Noise` is Gaussian noise added to the net input of the hidden units, in training and testing. The network learns to override it on unequal conflicts (`In67` stays at 1), so it only makes the choice on ties vary across repetitions (`TieConsist`, with a coin flip at about .59, dashed).

```Goal
##
mkdir noise
cd noise
jobs, noise := get("../sets/noise/Jobs"), get("../sets/noise/Noise")
##
pltNoise := lab.NewPlot(b).SetTitle("Noise (training and testing)").SetXLabel("Noise").SetYLabel("Probability")
pltNoise.Style.Legend.Position.YOffs.Dp(250)
for _, st := range []string{"In67", "TieConsist", "Blend"} {
	line(pltNoise, noise, runs(jobs, st), st)
}
plots.NewHLine(pltNoise, 0.59).Styler(func(s *plot.Style) { s.Line.Dashes = plot.Dashed })
errors.Log(pltNoise.SaveImage(filepath.Join(resDir, "conflict_ff_noise.png")))
```

## History dependence

Without carryover, the choice does not depend on the previous one: a minority choice is as likely after a minority choice as after a majority one.

```Goal
##
mkdir history
cd history
jobs, labels := get("../sets/history/Jobs"), get("../sets/history/Label")
##
pltHist := lab.NewPlot(b).SetTitle("History dependence").SetYLabel("P(minority choice)").SetLegendLeft(true)
pltHist.NominalX(tensor.AsStringSlice(labels)...)
bars(pltHist, runs(jobs, "MinorPrevMinor"), "MinorPrevMinor", -0.2)
bars(pltHist, runs(jobs, "MinorPrevMajor"), "MinorPrevMajor", 0.2)
errors.Log(pltHist.SaveImage(filepath.Join(resDir, "conflict_ff_history.png")))
```
