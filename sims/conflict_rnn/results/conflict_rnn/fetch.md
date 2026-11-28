+++
Title = "Get the results of the jobs"
Requires = ["simmer"]
After = ["helpers"]
+++

# conflict_rnn: get the results of the jobs

The recurrent backprop network, trained only on consistent inputs, and tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching). See the search docs in `search.go` and the README of the sim.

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

Carryover: the `Decay` of the activity between trials (1 = none carries over), from searches 1 and 2.

```Goal
##
mkdir sets/decay
cd sets/decay
Jobs := ["ore00035", "ore00036", "ore00037", "ore00038", "ore00039", "ore00004", "ore00005", "ore00006", "ore00007", "ore00008", "ore00009", "ore00010", "ore00011", "ore00012", "ore00013", "ore00003"]
Decay := [0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.]
##
fetch(Jobs)
```

Test noise in both hidden layers (`TestNoise`, `Decay` 1), from searches 3 and 4.

```Goal
##
mkdir sets/noise_all
cd sets/noise_all
Jobs := ["ore00058", "ore00059", "ore00060", "ore00061", "ore00062", "ore00083", "ore00084", "ore00085", "ore00086", "ore00087", "ore00088", "ore00063"]
TestNoise := [0., 0.25, 0.5, 1., 2., 2.25, 2.5, 2.75, 3., 3.25, 3.5, 4.]
##
fetch(Jobs)
```

Test noise in `Hidden1` only, from search 5.

```Goal
##
mkdir sets/noise_h1
cd sets/noise_h1
Jobs := ["ore00104", "ore00105", "ore00106", "ore00107", "ore00108", "ore00109", "ore00110", "ore00111", "ore00112"]
TestNoise := [0., 2., 3., 4., 5., 6., 8., 10., 12.]
##
fetch(Jobs)
```

Test noise in `Hidden2` only, from search 5.

```Goal
##
mkdir sets/noise_h2
cd sets/noise_h2
Jobs := ["ore00104", "ore00113", "ore00114", "ore00115", "ore00116", "ore00117"]
TestNoise := [0., 2., 3., 4., 6., 8.]
##
fetch(Jobs)
```

The jobs of the choice curves.

```Goal
##
mkdir sets/choice
cd sets/choice
Jobs := ["ore00104", "ore00004", "ore00086", "ore00110"]
Label := ["no noise", "Decay .5", "TestNoise 3", "TestNoise 8 Hidden1"]
##
fetch(Jobs)
```

The jobs of the history dependence plot.

```Goal
##
mkdir sets/history
cd sets/history
Jobs := ["ore00004", "ore00038", "ore00086", "ore00110"]
Label := ["Decay .5", "Decay .3", "TestNoise 3", "TestNoise 8 Hidden1"]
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
