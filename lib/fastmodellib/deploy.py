from traitlets.config import Config
import os
import json
import pathlib
import shutil
import subprocess
import shlex
import psutil
import ast
import uuid
from functools import cmp_to_key
import asyncio
from itertools import product
import sys

import papermill as pm
import nbformat as nbf
from nbconvert.exporters import PythonExporter

PORT_START = 29750

DS_CONFIG_ID = "ds_config"
LOGDIR_ID = "logdir"
LOGFILE_ID = "logfile"
OVERRIDE_LOGDIR_ID = "override_logdir"
NUM_GPUS_ID = "num_gpus"
TRAIN_ARGS_ID = "training_args"


def make_param_grid(*args, **kwargs):
    iterables = list(args) + list(kwargs.values())
    return list(product(*iterables))

def export_notebook(path, out_dir=None):
    ''' Exports a jupyter notebook to a Python script 
        The filename will be appened with a ".py" extension.

    '''
    path = pathlib.Path(path).absolute()

    # save to python file
    c = Config()
    e = PythonExporter(c)
    out = e.from_filename(path)
    if out_dir is None:
        out_dir = path.parents[0]
    else:
        out_dir = pathlib.Path(out_dir)
    py_path = out_dir.joinpath(path.with_suffix(".py").name).absolute()
    with open(py_path, "w") as f:
        f.write(out[0])
    return py_path




def compare_placement(a,b):
    ''' Compares to placement strategies
        Sorts by maximizing device batch_size,
        then by num_gpus.
    '''
    if a[2] == b[2]:
        return a[1] - b[1]
    else:
        return a[2] - b[2]


def get_int_factors(n):
    ''' Returns all integer solutions to n=a*b*c with n,a,b,c being Integers '''
    
    divisors = [x for x in range(1,n+1) if n % x == 0][::-1]
    all_divisors = {i:[x for x in range(1, i+1) if i%x==0][::-1] for i in divisors}
    factors = []
    for x in divisors:
        for y in all_divisors[n//x]:
            z = n // (x*y)
            factors.append((x,y,z))
    return factors

def get_device_placement(batch_size, max_device_batch_size, max_gpus, min_gpus=1):
    ''' Returns device_batch_size, num_gpus, grad_acc_steps for the given configuration.
        It attempts to maximize device batch size first, then num_gpus and lastly grad_acc
    '''
    factors = get_int_factors(batch_size)
    solutions = list(filter(lambda x: x[0] <= max_device_batch_size and x[1] <= max_gpus and x[1] >= min_gpus, factors))
    solutions = sorted(solutions, key=cmp_to_key(compare_placement))

    if len(solutions) == 0:
        raise ValueError(f"Found no solutions for batch_size={batch_size}, max_device_batch_size={max_device_batch_size} " \
                         f"and max_gpus={max_gpus}!")
    return solutions[0]


class ModelTask():

    @classmethod
    def is_runnable(cls, notebook):
        '''
        Returns True if the current class can (theoretically) run the notebook
        '''
        raise NotImplementedError()

    @classmethod
    def _update_params_for_papermill(cls, logdir, config, params):
        ''' 
        Run your class specific logic during papermilling
        a notebook.
        If your derive any arguments needed for cls instantiation,
        make sure to return a corresponding dict!
        '''
        return {}

    @classmethod
    def from_notebook(cls, notebook_path, **params):
        notebook_path = pathlib.Path(notebook_path).absolute()

        # parse config
        config = pm.inspect_notebook(notebook_path)
        # TODO: defaults???

        num_gpus = params.get(NUM_GPUS_ID, None)
        if num_gpus is None:
            if isinstance(num_gpus := config.get(NUM_GPUS_ID, 1), dict):
                num_gpus = ast.literal_eval(num_gpus["default"])

        override_logdir = params.get(OVERRIDE_LOGDIR_ID, False)
        if OVERRIDE_LOGDIR_ID not in params and (override_logdir := config.get(OVERRIDE_LOGDIR_ID, False)) != False:
            override_logdir = ast.literal_eval(override_logdir["default"])

        logdir = params.get(LOGDIR_ID, None)
        if logdir is not None:
            logdir = pathlib.Path(logdir)
        else:
            if (logdir:= config.get(LOGDIR_ID, None)) is None:
                raise ValueError("No 'logdir' was specified in the experiment config!")
            logdir = pathlib.Path(ast.literal_eval(logdir["default"]))
            if not logdir.is_absolute():
                logdir = notebook_path.parents[0].joinpath(logdir)

        logfile = params.get(LOGFILE_ID, None)

        # remove log dir, if instructed and existing
        if override_logdir and logdir.exists():
            shutil.rmtree(logdir)

        # create logdir and parents
        logdir.mkdir(exist_ok=True, parents=True)

        init_kwargs = cls._update_params_for_papermill(logdir, config, params)
        init_kwargs = {} if init_kwargs is None else init_kwargs

        # parameterize notebook with papermill
        expbook_path = notebook_path.parents[0].joinpath(notebook_path.stem + f"_{uuid.uuid4()}.ipynb")
        pm.execute_notebook(
            notebook_path,
            expbook_path,
            prepare_only=True,
            parameters=params,
        )

        # copy notebook, parameterized notebook and python script to logdir for reproducibility :))))
        shutil.copyfile(notebook_path, logdir.joinpath(notebook_path.name))

        shutil.copyfile(expbook_path, logdir.joinpath(expbook_path.name))

        # export python script to logdir
        log_py_path = export_notebook(expbook_path, out_dir=logdir)
        py_path = export_notebook(expbook_path)

        # remove the redundant expbook from original folder
        expbook_path.unlink()

        obj = cls(script_path=py_path, logdir=logdir, num_gpus=num_gpus, logfile=logfile, **init_kwargs)
        return obj
    
    def __init__(self, script_path, logdir, num_gpus=1, logfile=None):
        self.script_path = script_path
        self.logdir = logdir
        self.num_gpus = num_gpus
        self._deployed = asyncio.Future()
        self._task = None
        self.cancelled = False
        self.logfile = logfile
        
    async def await_deployment(self):
        ''' Returns once the task is deployed '''
        await self._deployed
        return

    async def await_done(self):
        await self.await_deployment()
        await self._task
        return
        
    def cancel(self):
        if not self._deployed.done():
            self._deployed.cancel()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self.cancelled = True

    async def run(self, gpus, port):
        raise NotImplementedError()

    def _clean_up(self):
        self.script_path.unlink()

    def _get_default_logfile(self):
        return "out.log"
        
    def deploy(self, gpus, port):
        if self.cancelled:
            raise asyncio.CancelledError()
        if len(gpus) != self.num_gpus:
            raise ValueError(f"Task needs {self.num_gpus} gpus, but {len(gpus)} were given ({gpus})")

        self._task = asyncio.create_task(self.run(gpus, port))
        self._deployed.set_result(True)
        self._task.add_done_callback(lambda x: self._clean_up())
        return self._task

class PythonTask(ModelTask):
    '''
    Executes a python script using python launcher.
    '''

    @classmethod
    def is_runnable(cls, notebook):
        # we can start anything...
        return True

    def _get_default_logfile(self):
        return "python.log"

    async def run(self, gpus=[0], port=27500):
        if isinstance(gpus, int):
            gpus = [gpus]
        gpus = ",".join([str(x) for x in gpus])
        
        cmd = f"CUDA_VISIBLE_DEVICES={gpus} python {self.script_path}"
        print("Starting",cmd)

        # determine name of log file
        if self.logfile is None:
            self.logfile = self._get_default_logfile()
        out = self.logdir.joinpath(self.logfile)

        try:
            with open(out, "w") as f:
                f.write(cmd + "\n")
                # create suitable environment
                env = os.environ.copy()
                env["PATH"] = f"{sys.exec_prefix}/bin:{env['PATH']}"
                p = await asyncio.create_subprocess_shell(cmd, shell=True, stdout=f, stderr=f, env=env)
                self.p = p
                await p.wait()
        except asyncio.CancelledError as e:
            print("cancelled, shutting down")
            process = psutil.Process(p.pid)
            children = [x for x in process.children(recursive=True) if "python" in x.cmdline()]
            for c in children:
                c.terminate()
            await p.wait()
            print("python terminated")
            raise e

class HuggingfaceTask(PythonTask):
    '''
    Adds extra logic for parsing TrainingArguments from jupyter notebooks.
    '''

    @classmethod
    def _update_params_for_papermill(cls, logdir, config, params):
        super()._update_params_for_papermill(logdir, config, params)

        # training arg handling
        updates = params.get(TRAIN_ARGS_ID, {})
        if "default" in (train_args:= config.get(TRAIN_ARGS_ID, {})):
            train_args = ast.literal_eval(train_args["default"])
        train_args.update(updates)
        if TRAIN_ARGS_ID in params:
            params[TRAIN_ARGS_ID] = train_args

class DeepSpeedTask(HuggingfaceTask):

    @classmethod
    def is_runnable(cls, notebook, **params):
        config = pm.inspect_notebook(notebook)
        keys = set(config.keys()).union(set(params.keys()))
        if DS_CONFIG_ID not in keys:
            return False

        return True


    def _get_default_logfile(self):
        return "deepspeed.log"

    @classmethod
    def _update_params_for_papermill(cls, logdir, config, params):
        ''' 
        Run your class specific logic during papermilling
        a notebook.
        If your derive any arguments needed for cls instantiation,
        make sure to return a corresponding dict!
        '''
        super()._update_params_for_papermill(logdir, config, params)

        # checking the training args, if present
        if (train_args := params.get(TRAIN_ARGS_ID, None)) is not None:
            if train_args.get("do_train", False) and train_args.get("do_predict", False):
                print("Running training and prediction in the same process might cause cuda OOMs!")

        # deepspeed config handling
        if (ds_config := config.get(DS_CONFIG_ID, None)) is None:
            raise ValueError("No 'ds_config' argument was specified in the experiment config!")
        ds_config = ast.literal_eval(ds_config["default"])

        if isinstance(ds_config, dict):
            ds_config_path = logdir.joinpath("ds_config.json")
            with open(ds_config_path, "w") as f:
                json.dump(ds_config, f, indent=4)
        elif isinstance(ds_config, str):
            # if ds_config is a str: copy file to logdir
            ds_config = pathlib.Path(ds_config)
            # target path in logdir
            ds_config_path = logdir.joinpath(ds_config.name)
            shutil.copyfile(ds_config, ds_config_path)

        return {"config_path": ds_config_path}

    def __init__(self, script_path, config_path, logdir, num_gpus=1, **kwargs):
        super().__init__(script_path, logdir, num_gpus, **kwargs)
        self.config_path = config_path

    async def run(self, gpus=[0], port=27500):
        if isinstance(gpus, int):
            gpus = [gpus]
        gpus = [str(x) for x in gpus]
        gpu_str = f"localhost:{','.join(gpus)}"

        cmd = f"deepspeed --include={gpu_str} --master_port={port} {self.script_path} --deepspeed {self.config_path}"
        print("Starting",cmd)

        # determine name of log file
        if self.logfile is None:
            self.logfile = self._get_default_logfile()
        ds_out = self.logdir.joinpath(self.logfile)

        try:
            with open(ds_out, "w") as f:
                f.write(cmd + "\n")
                # create suitable environment
                env = os.environ.copy()
                env["PATH"] = f"{sys.exec_prefix}/bin:{env['PATH']}"
                p = await asyncio.create_subprocess_shell(cmd, shell=True, stdout=f, stderr=f, env=env)
                await p.wait()
        except asyncio.CancelledError as e:
            print("cancelled, shutting down")
            # we need to find the deepspeed launcher process...
            process = psutil.Process(p.pid)
            children = [x for x in process.children(recursive=True) if "deepspeed.launcher.launch" in x.cmdline()]
            if len(children) != 1:
                raise ValueError("Failed to find deepspeed launcher process, did it crash?")
            launcher = children[0]
            launcher.terminate()
            await p.wait()
            print("ds terminated")
            raise e
        return 1

    
class ModelDeployer():
    def __init__(self, slots=9, port_range_start=27500):
        self.tasks = []
        self.finished = []
        self.slots = slots
        self.available = set(range(self.slots))
        self._portmap = {i:port_range_start+i for i in self.available}
        self._task2slot = {}
        
        self.in_use = set()
        self.pending = []

    def stop_all(self):
        self.pending.clear()
        for t in self.tasks:
            t.cancel()

    def _task_done(self, task):
        # free slots
        self.available.update(self._task2slot[task])
        self.tasks.remove(task)
        self.finished.append(task)
        # check for new deployments
        self._deploy()

    def _deploy(self):
        # check, whether any pending futures could be deployed
        to_remove = []
        for f in self.pending:
            if len(self.available) < f.num_gpus:
                continue
            if f.cancelled:
                to_remove.append(f)
                continue
            gpus = [self.available.pop() for _ in range(f.num_gpus)]
            port = self._portmap[gpus[0]]
            t = f.deploy(gpus, port)
            t.add_done_callback(self._task_done)
            self._task2slot[t] = gpus
            self.tasks.append(t)
            to_remove.append(f)

        # remove all started tasks from pending
        for f in to_remove:
            self.pending.remove(f)
    
    def status(self):
        print("pending", len(self.pending))
        print("tasks", len(self.tasks))
        print("finished", len(self.finished))        
        
    def enqueue(self, task=None, notebook=None, backend="auto", **notebook_params):
        '''
        Enqueue a ModelTask for deployment.
        `task`: A specific ModelTask object instantiated by you.
        `backend`: which launcher to use. Choose from "deepspeed" and "python".
            Defaults to "auto", in which case the backend is chosen according to the
            tasks class.
        `notebook`: Instead of an explicit task, you can also specify a notebook path, which
            will be converted accordingly.
            Note: `backend=auto` will not work here!
        `notebook_params`: Optional keywords to pass to papermill during notebook conversion.
        '''
        if (task is None and notebook is None) or (not task is None and not notebook is None): 
            raise ValueError("Specify either `task` or `notebook` (but not both)")
        if notebook is not None:
            if backend=="auto":
                backend = "python"
                if DeepSpeedTask.is_runnable(notebook):
                    backend = "deepspeed"

            if backend == "deepspeed":
                task = DeepSpeedTask.from_notebook(notebook, **notebook_params)
            elif backend == "python":
                task = PythonTask.from_notebook(notebook, **notebook_params)
            else:
                raise ValueError("supported values for `backend` are 'deepspeed' and 'python'")

        if backend == "auto":
            backend = "deepspeed" if isinstance(task, DeepSpeedTask) else "python"

        if task.num_gpus > self.slots:
            raise ValueError(f"Too many slots requested ({task.num_gpus}), only got {self.slots}")
        self.pending.append(task)
        self._deploy()
        return task