# Comparison of the conflict models

These plots compare the three models of the conflict task: the spiking axon model (`conflict`), and the feedforward (`conflict_ff`) and recurrent (`conflict_rnn`) backprop networks, from the saved data of the notebooks of the three sims (in the results directory of each), which this notebook loads into tensorfs without running them, so that it runs anywhere, without simmer. Each network is trained only on consistent inputs, and then tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching, `In67` = .67).

* axon: synaptic failure in testing (`PFail` .2, .3, .4).
* ff: test dropout (`TestDropout`, from 0 to .9).
* rnn: test noise (`TestNoise`, in both hidden layers or in `Hidden1` only), or carryover from the previous trial (`Decay` < 1).

The stats are those of the final test of each run (10 runs per job). The data of each sim are in the tensorfs directory named for its notebook, and those of each plot in a directory named for it. The plots are saved in this directory as `compare_*.png`.

```Goal
resDir := # notebook.Dir() # // the directory of the notebook, for the plots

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

// meanSEM records the values of each run of y (a row per point) as Runs,
// and their Mean and standard error (SEM), in the directory with the given
// name (or path) in the current directory.
func meanSEM(y tensor.Tensor, name string) {
	##
	pushd {name}
	set("Runs", y)
	Mean := y.mean(1)
	SEM := y.std(1) / sqrt(y.count(1))
	popd
	##
}

// line adds a line of the mean of y (a row per point, with the runs in the
// columns) against x, with standard error bars, labeled with the given
// label, whose data are in the directory with that name (see meanSEM).
func line(plt *plot.Plot, x, y tensor.Tensor, label string) {
	meanSEM(y, label)
	m, se := # get(label + "/Mean") #, # get(label + "/SEM") #
	clr := colors.Uniform(colors.Spaced(len(plt.Legend.Entries)))
	ln := plots.NewLine(plt, plot.Data{plot.X: x, plot.Y: m}).Styler(func(s *plot.Style) {
		s.Line.Color = clr
		s.Point.On = plot.On
		s.Point.Color = clr
		s.Point.Fill = clr
	})
	plots.NewYErrorBars(plt, plot.Data{plot.X: x, plot.Y: m, plot.High: se}).Styler(func(s *plot.Style) {
		s.Line.Color = clr
	})
	plt.Legend.Add(label, ln)
}

// tradeoff adds a line of the mean In67 against the mean Intrusion of the
// given jobs, whose data are in the directory with the given label.
func tradeoff(plt *plot.Plot, jobs tensor.Tensor, label string) {
	meanSEM(runs(jobs, "Intrusion"), label+"/Intrusion")
	meanSEM(runs(jobs, "In67"), label+"/In67")
	intr, in67 := # get(label + "/Intrusion/Mean") #, # get(label + "/In67/Mean") #
	clr := colors.Uniform(colors.Spaced(len(plt.Legend.Entries)))
	ln := plots.NewLine(plt, plot.Data{plot.X: intr, plot.Y: in67}).Styler(func(s *plot.Style) {
		s.Line.Color = clr
		s.Line.NegativeX = plot.On // intrusions can go down
		s.Point.On = plot.On
		s.Point.Color = clr
		s.Point.Fill = clr
	})
	plt.Legend.Add(label, ln)
}

// bars adds bars of the mean of y (a row per bar, with the runs in the
// columns), with standard error bars, at the given offset from each
// category, labeled with the given label (see meanSEM).
func bars(plt *plot.Plot, y tensor.Tensor, label string, offset float64) {
	meanSEM(y, label)
	m, se := # get(label + "/Mean") #, # get(label + "/SEM") #
	clr := colors.Uniform(colors.Spaced(len(plt.Legend.Entries)))
	bc := plots.NewBar(plt, plot.Data{plot.Y: m, plot.High: se}).Styler(func(s *plot.Style) {
		s.Width.Width = 0.4
		s.Width.Offset = offset
		s.Line.Fill = clr
	})
	plt.Legend.Add(label, bc)
}

// dashed adds a dashed reference line of y against x, labeled with the
// given label.
func dashed(plt *plot.Plot, x, y tensor.Tensor, label string) {
	ln := plots.NewLine(plt, plot.Data{plot.X: x, plot.Y: y}).Styler(func(s *plot.Style) {
		s.Line.Color = colors.Uniform(colors.Gray)
		s.Line.Dashes = []float32{6, 3}
	})
	plt.Legend.Add(label, ln)
}

// hline adds a dashed horizontal reference line at y.
func hline(plt *plot.Plot, y float64) {
	plots.NewHLine(plt, y).Styler(func(s *plot.Style) {
		s.Line.Dashes = []float32{6, 3}
	})
}

// newPlot returns a new plot with the given title and axis labels.
func newPlot(title, xlabel, ylabel string) *plot.Plot {
	plt := lab.NewPlot(b)
	plt.Style.Title = title
	plt.Style.XAxis.Label = xlabel
	plt.Style.YAxisLabel = ylabel
	return plt
}

// savePlot saves the plot as compare_<name>.png in the directory of the
// notebook, at a fixed size (the plot widget has not been sized yet).
func savePlot(plt *plot.Plot, name string) {
	plt.SetSize(image.Point{1200, 900})
	errors.Log(plt.SaveImage(# string(join(resDir, "compare_" + name + ".png")) #))
}
```

## Grading vs. intrusions

The backprop networks grade their choice toward matching (`In67` .67, dashed) only by corrupting the output (`Intrusion`): each point is a level of test dropout or noise, from none at the top left. The axon network reaches matching (`PFail` .4) with 13% intrusions, where the rnn needs about 45% and the ff does not reach it, and its intrusions go down as its choice approaches matching (from 24% at `PFail` .2).

```Goal
##
mkdir tradeoff
cd tradeoff
##
pltTrade := newPlot("Grading vs. intrusions", "Intrusion", "In67")
tradeoff(pltTrade, jobsOf("conflict", "pfail"), "axon PFail")
tradeoff(pltTrade, jobsOf("conflict_ff", "dropout"), "ff TestDropout")
tradeoff(pltTrade, jobsOf("conflict_rnn", "noise_all"), "rnn TestNoise")
tradeoff(pltTrade, jobsOf("conflict_rnn", "noise_h1"), "rnn TestNoise Hidden1")
hline(pltTrade, 0.67)
savePlot(pltTrade, "tradeoff")
```

## Choice curves

The choice curves of the axon network at `PFail` .4, and of the backprop networks at their levels of test dropout and noise that come closest to matching, against probability matching (dashed). The legend has the proportion of intrusions of each, which the curves leave out.

```Goal
##
mkdir choice
cd choice
Target := [0.17, 0.33, 0.5, 0.67, 0.83]
Jobs := ["conflict/jobs/ore00042", "conflict_ff/jobs/ore00049", "conflict_rnn/jobs/ore00110"]
Label := ["axon PFail .4", "ff TestDropout .9", "rnn TestNoise 8 Hidden1"]
##
pltChoice := newPlot("Choice curves", "Expected probability", "P(choice | input group)")
pltChoice.Style.Legend.Position.Left = true
dashed(pltChoice, Target, Target, "matching")
##
for i, j := range Jobs {
	intr := float64(mean(runs(j, "Intrusion")))
	line(pltChoice, Target, curve(j), fmt.Sprintf("%s (%.0f%% intrusions)", string(Label[i]), 100*intr))
}
##
savePlot(pltChoice, "choice")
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
pltHist := newPlot("History dependence", "", "P(minority choice)")
pltHist.NominalX(tensor.AsStringSlice(Label)...)
bars(pltHist, runs(Jobs, "MinorPrevMinor"), "MinorPrevMinor", -0.2)
bars(pltHist, runs(Jobs, "MinorPrevMajor"), "MinorPrevMajor", 0.2)
savePlot(pltHist, "history")
```
