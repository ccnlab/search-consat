# Comparison of the conflict models

These plots compare the three models of the conflict task: the spiking axon model (`conflict`), and the feedforward (`conflict_ff`) and recurrent (`conflict_rnn`) backprop networks, from the saved data of the notebooks of the three sims (in the results directory of each), which this notebook loads into tensorfs without running them, so that it runs anywhere, without simmer. Each network is trained only on consistent inputs, and then tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching, `In67` = .67).

* axon: synaptic failure in testing (`PFail` .2, .3, .4).
* ff: test dropout (`TestDropout`, from 0 to .9).
* rnn: test noise (`TestNoise`, in both hidden layers or in `Hidden1` only), or carryover from the previous trial (`Decay` < 1).

The stats are those of the final test of each run (10 runs per job). The data of each sim are in the tensorfs directory named for its notebook, and those of each plot in a directory named for it. The plots are saved in this directory as `compare_*.png`.

```Goal
resDir := notebook.Dir() // the directory of the notebook, for the plots
plot.SaveScale = 2 // bigger text and lines in the saved plots, which are shrunk in publications

// the bundles of the notebooks of the sims, whose data are loaded into
// tensorfs, in the directories named for them
for _, nb := range []string{"../conflict", "../../../conflict_ff/results/conflict_ff", "../../../conflict_rnn/results/conflict_rnn"} {
	errors.Log1(notebook.Load(filepath.Join(notebook.Dir(), nb)))
}

// jobsOf returns the jobs of the given set of jobs of the notebook with the
// given name, as paths of tensorfs, name/jobs/job, for runs.
func jobsOf(name, set string) tensor.Tensor {
	##
	return name + "/jobs/" + get("/" + name + "/sets/" + set + "/Jobs")
	##
}

// runs returns the values of the given stat (without its Test_ prefix)
// in each run of each of the given jobs (a string tensor of the paths of
// the jobs in tensorfs, as from jobsOf), as a [jobs, runs] matrix.
func runs(jobs tensor.Tensor, stat string) tensor.Tensor {
	##
	var rows []tensor.Tensor
	for _, j := range jobs {
		rows = append(rows, get("/" + j + "/train_run/Test_" + stat))
	}
	return vstack(rows...)
	##
}

// curve returns the choice curve of the given job: the In stats in order
// of their expected probabilities, as a [5, runs] matrix.
func curve(job tensor.Tensor) tensor.Tensor {
	##
	return vstack(runs(job, "In17"), runs(job, "In33"), runs(job, "In50"), runs(job, "In67"), runs(job, "In83"))
	##
}

// mismatch returns how unclean the output is in each run of each of the
// given jobs, as a [jobs, runs] matrix: 1 - MatchCos, the cosine between
// the output and the closest output pattern, which is 0 for a clean output
// of any group, including a clean intrusion of a group not in the inputs.
func mismatch(jobs tensor.Tensor) tensor.Tensor {
	# return 1 - runs(jobs, "MatchCos")
}

// meanSEM records the values of each run of y (a row per point) as Runs,
// and their Mean and standard error (SEM), in the directory with the given
// name (or path) in the current directory.
func meanSEM(y tensor.Tensor, name string) {
	##
	pushd {name}
	set("Runs", y)
	Mean := y.mean(1)
	SEM := y.sem(1)
	popd
	##
}

// line adds a line of the mean of y (a row per point, with the runs in the
// columns) against x, with a band of the standard error (mean +- SEM),
// labeled with the given label, whose data are in the directory with that
// name (see meanSEM).
func line(plt *plot.Plot, x, y tensor.Tensor, label string) {
	meanSEM(y, label)
	# m, se := get(label + "/Mean"), get(label + "/SEM")
	plots.NewPointLine(plt, plot.Data{plot.X: x, plot.Y: m}).AddLegend(label).Styler(func(s *plot.Style) {
		s.Point.Size.Pt(1.5) // small, so that the band shows
	})
	plots.NewBand(plt, plot.Data{plot.X: x, plot.Y: m, plot.High: se})
}

// tradeoff adds a line of the mean In67 against the mean mismatch of the
// given jobs (see mismatch), whose data are in the directory with the
// given label.
func tradeoff(plt *plot.Plot, jobs tensor.Tensor, label string) {
	meanSEM(mismatch(jobs), label+"/Mismatch")
	meanSEM(runs(jobs, "In67"), label+"/In67")
	# mm, in67 := get(label + "/Mismatch/Mean"), get(label + "/In67/Mean")
	plots.NewPointLine(plt, plot.Data{plot.X: mm, plot.Y: in67}).AddLegend(label).Styler(func(s *plot.Style) {
		s.Line.NegativeX = plot.On // the mismatch can go down
	})
}

// refLine adds a dashed horizontal reference line at y, labeled in the
// legend with the given label, if not empty.
func refLine(plt *plot.Plot, y float64, label string) {
	plots.NewHLine(plt, y).AddLegend(label).Styler(func(s *plot.Style) { s.Line.Dashes = plot.Dashed })
}

// bars adds bars of the mean of y (a row per bar, with the runs in the
// columns), with standard error bars, at the given offset from each
// category, labeled with the given label (see meanSEM).
func bars(plt *plot.Plot, y tensor.Tensor, label string, offset float64) {
	meanSEM(y, label)
	# m, se := get(label + "/Mean"), get(label + "/SEM")
	plots.NewBar(plt, plot.Data{plot.Y: m, plot.High: se}).AddLegend(label).Styler(func(s *plot.Style) {
		s.Width.Width = 0.4
		s.Width.Offset = offset
	})
}
```

## Grading vs. output noise

The backprop networks grade their choice toward matching (`In67` .67, dashed) only by making the output noisier (`Mismatch`, 1 - `MatchCos`, the cosine between the output and the closest output pattern): each point is a level of synaptic failure (axon, `PFail`), test dropout (ff, `TestDropout`) or test noise (rnn, `TestNoise`, in both hidden layers or in `Hidden1` only), from none at the left. Without noise, the backprop networks choose the majority nearly always (top left), while the axon network is flatter than matching (`In67` .58), and synaptic failure makes it sharper. The axon network reaches matching (`PFail` .4) with a `Mismatch` of .14, about the same as the rnn with noise in `Hidden1` only, while the rnn with noise in both hidden layers and the ff do not reach it (at .26). Unlike the rnn, though, whose intrusions at matching are about half of the trials, and random, the axon network has 13% intrusions, mostly repeats of the previous intrusion (carryover), and they go down as its choice approaches matching (from 29% without synaptic failure), while its `Mismatch` goes up slightly (from .07). Without dropout, the output of the ff is not quite clean (.05), as its outputs are graded.

```Goal
##
mkdir tradeoff
cd tradeoff
##
pltTrade := lab.NewPlot(b).SetTitle("Grading vs. output noise").SetXLabel("Mismatch (1 - MatchCos)").SetYLabel("In67")
tradeoff(pltTrade, jobsOf("conflict", "pfail"), "axon")
tradeoff(pltTrade, jobsOf("conflict_ff", "dropout"), "ff")
tradeoff(pltTrade, jobsOf("conflict_rnn", "noise_all"), "rnn")
tradeoff(pltTrade, jobsOf("conflict_rnn", "noise_h1"), "rnn Hidden1")
refLine(pltTrade, 0.67, "")
errors.Log(pltTrade.SaveImage(filepath.Join(resDir, "compare_tradeoff.png")))
```

## Choice curves

The choice curves of the axon network at `PFail` .4, and of the backprop networks at their levels of test dropout and noise that come closest to matching, against probability matching (dashed). The curves leave out the intrusions, which are in the next plot.

```Goal
##
mkdir choice
cd choice
Target := [0.17, 0.33, 0.5, 0.67, 0.83]
Jobs := ["conflict/jobs/ore00042", "conflict_ff/jobs/ore00049", "conflict_rnn/jobs/ore00110"]
Label := ["axon PFail .4", "ff TestDropout .9", "rnn TestNoise 8 H1"]
##
pltChoice := lab.NewPlot(b).SetTitle("Choice curves").SetXLabel("Expected probability").SetYLabel("P(choice | input group)").SetLegendBottom(true)
plots.NewLine(pltChoice, plot.Data{plot.X: Target, plot.Y: Target}).AddLegend("matching").Styler(func(s *plot.Style) {
	s.Line.Color = plot.Gray
	s.Line.Dashes = plot.Dashed
})
##
for i, j := range Jobs {
	line(pltChoice, Target, curve(j), string(Label[i]))
}
##
errors.Log(pltChoice.SaveImage(filepath.Join(resDir, "compare_choice.png")))
```

The noise of the output (`Mismatch`) and the intrusions of the same networks: the rnn has about the same `Mismatch` as the axon network, but almost three times the intrusions, which are random, while those of the axon network mostly repeat the intrusion of the previous trial (carryover).

```Goal
##
mkdir noise
cd noise
##
pltNoise := lab.NewPlot(b).SetTitle("Output noise and intrusions").SetYLabel("Proportion").SetLegendLeft(true)
pltNoise.NominalX(tensor.AsStringSlice(Label)...)
pltNoise.Style.XAxis.Rotation = -20
bars(pltNoise, mismatch(Jobs), "Mismatch", -0.2)
bars(pltNoise, runs(Jobs, "Intrusion"), "Intrusion", 0.2)
errors.Log(pltNoise.SaveImage(filepath.Join(resDir, "compare_noise.png")))
```

## History dependence

The probability of a minority choice after a minority or a majority choice on the previous trial. In the axon network, and in the rnn with carryover (`Decay` .5), a minority choice is mostly repeated from the previous trial (perseveration); with test noise or dropout, it does not depend on the previous trial.

```Goal
##
mkdir history
cd history
Jobs := ["conflict/jobs/ore00042", "conflict_rnn/jobs/ore00004", "conflict_rnn/jobs/ore00110", "conflict_ff/jobs/ore00049"]
Label := ["axon PFail .4", "rnn Decay .5", "rnn TestNoise 8 H1", "ff TestDropout .9"]
##
pltHist := lab.NewPlot(b).SetTitle("History dependence").SetYLabel("P(minority choice)")
pltHist.NominalX(tensor.AsStringSlice(Label)...)
pltHist.Style.XAxis.Rotation = -20
bars(pltHist, runs(Jobs, "MinorPrevMinor"), "after minority", -0.2)
bars(pltHist, runs(Jobs, "MinorPrevMajor"), "after majority", 0.2)
errors.Log(pltHist.SaveImage(filepath.Join(resDir, "compare_history.png")))
```
