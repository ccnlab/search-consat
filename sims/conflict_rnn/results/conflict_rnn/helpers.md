# conflict_rnn: helper functions

The helper functions of the notebook, which run first (see the `After` of the other files): `runs` gets the values of a stat in each run of a set of jobs, from their results in tensorfs, and the others make the lines and bars of the plots, with their data in tensorfs, and save the plots.

```Goal
resDir := # notebook.Dir() # // the directory of the notebook, for the plots
jobsDir := # join(pwd(), "jobs") # // the results of the jobs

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

// savePlot saves the plot as conflict_rnn_<name>.png in the directory of the
// notebook, at a fixed size (the plot widget has not been sized yet).
func savePlot(plt *plot.Plot, name string) {
	plt.SetSize(image.Point{1200, 900})
	errors.Log(plt.SaveImage(# string(join(resDir, "conflict_rnn_" + name + ".png")) #))
}
```
