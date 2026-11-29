+++
Title = "Get the results of the jobs"
Requires = ["simmer"]
After = ["helpers"]
+++

# conflict: get the results of the jobs

The spiking axon network, with the k = 6 slot task, trained only on consistent inputs, and tested with inputs from two groups, so that the choice of a group should be in proportion to the evidence for it: e.g., 4 of 6 slots for the majority group should give a choice of it 67% of the time (probability matching). The jobs differ in `PFail`, the probability of synaptic failure in testing (with the output activity decayed between trials). See the README of the sim.

This file gets the results of the jobs from simmer, so it only runs there (see its `Requires`). Each set of jobs that `analysis.md` compares is in `sets/<name>`, with the ids of its jobs (`Jobs`) and the values that tell them apart (such as the parameter that differs, or a `Label`), and the `train_run` and `test_epoch` results of the jobs are in `jobs/<job>/train_run` and `jobs/<job>/test_epoch`. Both are marked as persistent, and saved in the `data` directory of the notebook at the end, so that `analysis.md` can run anywhere on them.

```Goal
// fetch opens the train_run and test_epoch results of the given jobs (a
// string tensor of job ids) into the jobs directory, if they are not there yet.
func fetch(jobs tensor.Tensor) {
	##
	pushd {jobsDir}
	for _, j := range jobs {
		if !exists(j + "/test_epoch") {
			errors.Log1(simmer.OpenJob(string(j), "train_run", "test_epoch"))
		}
	}
	popd
	##
}
```

Synaptic failure in testing (`PFail`), from none to .4, 10 runs each.

```Goal
##
mkdir sets/pfail
cd sets/pfail
Jobs := ["ore00045", "ore00044", "ore00043", "ore00042"]
PFail := [0, 0.2, 0.3, 0.4]
Label := ["PFail 0", "PFail .2", "PFail .3", "PFail .4"]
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
