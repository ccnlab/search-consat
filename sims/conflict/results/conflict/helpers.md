# conflict: helper functions

The helper functions of the notebook, which run first (see the `After` of the other files): `runs` gets the values of a stat in each run of a set of jobs, from their results in tensorfs, `epochs` gets those of each test during training, and the others make the lines and bars of the plots, with their data in tensorfs, and save the plots.

```Goal
resDir := notebook.Dir() // the directory of the notebook, for the plots
plot.SaveScale = 2 // bigger text and lines in the saved plots, which are shrunk in publications
# jobsDir := join(pwd(), "jobs") // the results of the jobs

// runs returns the values of the given stat (without its Test_ prefix)
// in each run of each of the given jobs (a string tensor of job ids), as a
// [jobs, runs] matrix.
func runs(jobs tensor.Tensor, stat string) tensor.Tensor {
	##
	pushd {jobsDir}
	var rows []tensor.Tensor
	for _, j := range jobs {
		rows = append(rows, get(j + "/train_run/Test_" + stat))
	}
	popd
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

// epochs returns the values of the given stat in each test during the training of the given job, from its test_epoch
// results, as a [tests, runs] matrix (a row per test), and the training
// epochs of the tests.
func epochs(job, stat string) (x, y tensor.Tensor) {
	##
	pushd {jobsDir}
	ep := get(job + "/test_epoch/TrainEpoch")
	v := get(job + "/test_epoch/" + stat)
	popd
	x = unique(ep)
	##
	nt := x.Len() // the rows are in order of run, then of epoch
	y = tensor.Transpose(tensor.Reshape(v, v.Len()/nt, nt))
	return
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
