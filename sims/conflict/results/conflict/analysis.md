+++
Title = "Results"
After = ["helpers", "fetch"]
+++

# conflict results

The spiking axon network, with the k = 6 slot task, trained only on consistent inputs, and tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching). The jobs differ in `PFail`, the probability of synaptic failure in testing (with the output activity decayed between trials). See the README of the sim.

The stats are those of the final test of each run (10 runs per job), from the `Test_` columns of the `train_run` results:

* `In83`, `In67`, `In50`, `In33`, `In17`: the probability of choosing an input group with that expected probability, among the trials with a choice of one of the input groups (leaving out blends and intrusions).
* `Mismatch`: 1 - `MatchCos`, the cosine between the output and the closest output pattern, averaged over trials: how noisy (unclean) the output is, without a threshold. It is 0 for a clean output of any group, so it does not count a clean output of a group that is not in the inputs.
* `Intrusion`: the proportion of trials whose output is mostly of groups that are not in the inputs (above a threshold), whether noisy or clean. `IntrusionPrev`: the proportion of intrusions that repeat the intrusion of the previous trial (about 1/3 by chance). `Blend`: the proportion of trials with no clear choice between the two input groups.
* `MinorPrevMinor`, `MinorPrevMajor`: the probability of choosing the minority group on unequal conflict trials, after a minority or a majority choice on the previous trial. Equal values mean that the choice does not depend on the previous trial; a higher `MinorPrevMinor` is perseveration.
* `Consist`, `TieConsist`: the consistency of the choice for the same item across its 20 repetitions in a test (1 = always the same choice), for all of the conflict items, and for the tied ones (about .59 = a coin flip).

The data are in the tensorfs directory of the notebook: the sets of jobs in `sets/<name>` and their results in `jobs/<job>/train_run` (from `fetch.md`, or the saved `data` directory), and those of each plot in a directory named for it, with a directory for each line of the plot, which has the values of each run (`Runs`, a row per point), and their `Mean` and standard error (`SEM`). The helper functions are in `helpers.md`, and the plots are saved in this directory as `conflict_*.png`. The `test_epoch` results of the jobs have the same stats (without the `Test_` prefix) for each test during training.

## Choice curves

The choice curves with synaptic failure (`PFail`) from none to .4, against probability matching (dashed). At `PFail` .4, the choice matches the evidence for the 4:2 conflicts (`In67` .67), and is sharper than matching for the 5:1 conflicts (`In83` .97). With less synaptic failure, it is flatter than matching for the 4:2 conflicts (`In67` .58 at 0 and .2). Without synaptic failure, the 5:1 conflicts match (`In83` .84), so the curve is flatter in the middle than at the ends.

```Goal
##
mkdir choice
cd choice
jobs, labels := get("../sets/pfail/Jobs"), get("../sets/pfail/Label")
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
errors.Log(pltChoice.SaveImage(filepath.Join(resDir, "conflict_choice.png")))
```

## Training

The choice curve during training at `PFail` .4, tested every 10 epochs (`In50` is .5 by symmetry, so it is left out). Early in training, the network nearly always chooses the majority group (winner-take-all: `In67` .99 at 30 epochs); as it learns, after about 50 epochs, the minority choices increase toward probability matching (`In67` .67 at 150 epochs), while the 5:1 conflicts stay sharp (`In83` .97).

```Goal
##
mkdir training
cd training
jobs := get("../sets/pfail/Jobs")
##
job := tensor.AsStringSlice(jobs)[3] // PFail .4
pltTrain := lab.NewPlot(b).SetTitle("Training (PFail .4)").SetXLabel("Epoch").SetYLabel("P(choice | input group)").SetLegendLeft(true)
pltTrain.Style.Legend.Position.YOffs.Ph(52)
for _, st := range []string{"In83", "In67", "In33", "In17"} {
	x, y := epochs(job, st)
	line(pltTrain, x, y, st)
}
errors.Log(pltTrain.SaveImage(filepath.Join(resDir, "conflict_training.png")))
```

## Synaptic failure

More synaptic failure makes the choice follow the evidence more (`In67` from .58 to .67) and more consistent across the repetitions of the same item (`Consist` from .46 to .62), with fewer intrusions (from .29 to .13), but a slightly noisier output (`Mismatch` from .07 to .14). Most of the intrusions repeat the intrusion of the previous trial (`IntrusionPrev` .77 to .94, about 1/3 by chance): they come from carryover, not noise.

```Goal
##
mkdir pfail
cd pfail
jobs, pfail := get("../sets/pfail/Jobs"), get("../sets/pfail/PFail")
##
pltPF := lab.NewPlot(b).SetTitle("Synaptic failure").SetXLabel("PFail").SetYLabel("Probability").SetLegendLeft(true)
for _, st := range []string{"In67", "Consist", "Intrusion", "IntrusionPrev"} {
	line(pltPF, pfail, runs(jobs, st), st)
}
line(pltPF, pfail, mismatch(jobs), "Mismatch")
pltPF.Plotters[0].Stylers().Add(func(s *plot.Style) { s.Range.SetMin(0).SetMax(1.3) }) // room for the legend at the top
errors.Log(pltPF.SaveImage(filepath.Join(resDir, "conflict_pfail.png")))
```

## History dependence

The probability of a minority choice after a minority or a majority choice on the previous trial: the activity that carries over from the previous trial makes the network repeat a minority choice.

```Goal
##
mkdir history
cd history
jobs, labels := get("../sets/pfail/Jobs"), get("../sets/pfail/Label")
##
pltHist := lab.NewPlot(b).SetTitle("History dependence").SetYLabel("P(minority choice)")
pltHist.NominalX(tensor.AsStringSlice(labels)...)
bars(pltHist, runs(jobs, "MinorPrevMinor"), "after minority", -0.2)
bars(pltHist, runs(jobs, "MinorPrevMajor"), "after majority", 0.2)
errors.Log(pltHist.SaveImage(filepath.Join(resDir, "conflict_history.png")))
```

## Competition during settling

The number of lead changes between the two input groups during settling, and the cycle at which the network commits, for minority and majority choices: minority choices come from more lead changes and later commitment, more so with more synaptic failure. Without synaptic failure, the two hardly differ.

```Goal
##
mkdir compete
cd compete
jobs, labels := get("../sets/pfail/Jobs"), get("../sets/pfail/Label")
##
pltSwap := lab.NewPlot(b).SetTitle("Lead changes").SetYLabel("LeadSwaps").SetLegendLeft(true)
pltSwap.NominalX(tensor.AsStringSlice(labels)...)
bars(pltSwap, runs(jobs, "LeadSwapsMinor"), "minority choice", -0.2)
bars(pltSwap, runs(jobs, "LeadSwapsMajor"), "majority choice", 0.2)
errors.Log(pltSwap.SaveImage(filepath.Join(resDir, "conflict_leadswaps.png")))

pltCommit := lab.NewPlot(b).SetTitle("Commitment").SetYLabel("CommitCyc").SetLegendLeft(true)
pltCommit.NominalX(tensor.AsStringSlice(labels)...)
bars(pltCommit, runs(jobs, "CommitCycMinor"), "minority choice", -0.2)
bars(pltCommit, runs(jobs, "CommitCycMajor"), "majority choice", 0.2)
errors.Log(pltCommit.SaveImage(filepath.Join(resDir, "conflict_commit.png")))
```
