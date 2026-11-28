+++
Title = "Get the results of the jobs"
Requires = ["simmer"]
After = ["helpers"]
+++

# conflict_ff: get the results of the jobs

The feedforward backprop network, trained only on consistent inputs, and tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching). Being feedforward, it has no carryover from one trial to the next. See `search.go` and the README of the sim.

This file gets the results of the jobs from simmer, so it only runs there (see its `Requires`). Each set of jobs that `analysis.md` compares is in `sets/<name>`, with the ids of its jobs (`Jobs`) and the values that tell them apart (such as the parameter that differs, or a `Label`), and the `train_run` results of the jobs are in `jobs/<job>/train_run`. Both are marked as persistent, and saved in the `data` directory of the notebook at the end, so that `analysis.md` can run anywhere on them.

```Goal
// fetch opens the train_run results of the given jobs (a string tensor of
// job ids) into the jobs directory, if they are not there yet.
func fetch(jobs tensor.Tensor) {
	##
	pushd {jobsDir}
	for _, j := range jobs {
		if !exists(j) {
			errors.Log1(simmer.OpenJob(string(j), "train_run"))
		}
	}
	popd
	##
}
```

Test dropout (`TestDropout`: a new random pattern of hidden units dropped on every test trial, like the synaptic failures of the axon model), from searches 1 and 2.

```Goal
##
mkdir sets/dropout
cd sets/dropout
Jobs := ["ore00008", "ore00019", "ore00020", "ore00021", "ore00022", "ore00023", "ore00024", "ore00025", "ore00026", "ore00027", "ore00028", "ore00042", "ore00043", "ore00044", "ore00045", "ore00046", "ore00047", "ore00048", "ore00049"]
TestDropout := [0., 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
##
fetch(Jobs)
```

Hidden layer sizes with test dropout .8, from search 3 (15 is the base size).

```Goal
##
mkdir sets/hidden
cd sets/hidden
Jobs := ["ore00060", "ore00077", "ore00076", "ore00075"]
HiddenSize := [15., 10., 7., 5.]
##
fetch(Jobs)
```

Noise in the hidden net inputs, in training and testing (`Noise`), from search 1.

```Goal
##
mkdir sets/noise
cd sets/noise
Jobs := ["ore00008", "ore00029", "ore00030", "ore00031", "ore00032", "ore00033", "ore00034"]
Noise := [0., 0.1, 0.2, 0.5, 1., 2., 4.]
##
fetch(Jobs)
```

The jobs of the choice curves.

```Goal
##
mkdir sets/choice
cd sets/choice
Jobs := ["ore00041", "ore00028", "ore00047", "ore00049"]
Label := ["base", "TestDropout .5", "TestDropout .8", "TestDropout .9"]
##
fetch(Jobs)
```

The jobs of the history dependence plot.

```Goal
##
mkdir sets/history
cd sets/history
Jobs := ["ore00047", "ore00048", "ore00049"]
Label := ["TestDropout .8", "TestDropout .85", "TestDropout .9"]
##
fetch(Jobs)
```

Save the sets and the results of the jobs in the `data` directory of the notebook.

```Goal
##
persist sets
persist jobs
##
errors.Log(notebook.SaveData())
```
