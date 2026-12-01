import glob
import argparse
import subprocess
import re
import sys
import psutil
import os
from functools import lru_cache
from wsgiref.simple_server import make_server, WSGIRequestHandler
from prometheus_client.core import GaugeMetricFamily, CounterMetricFamily
from prometheus_client import make_wsgi_app


GPU_UUID_RE = re.compile('(GPU|MIG)-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})')


@lru_cache(maxsize=100)
def get_username(uid):
    """
    Convert a numerical uid to a username
    """
    command = ['/usr/bin/id', '--name', '--user', '{}'.format(uid)]
    return subprocess.check_output(command).strip().decode()


def cgroup_processes(job_dir):
    """
    Find all the PIDs for a cgroup of a job
    """
    procs = []
    res_uid = -1
    for (path, _, _) in os.walk(job_dir):
        with open(os.path.join(path, "cgroup.procs"), 'r') as fprocs:
            for proc in fprocs.readlines():
                pid = int(proc)
                try:
                    ps = psutil.Process(pid)
                    uid = ps.uids().real
                    if uid != 0:
                        res_uid = uid
                        procs.append(pid)
                except psutil.NoSuchProcess:
                    pass
    return res_uid, procs


def split_range(range_str):
    """"
    split a range such as "0-1,3,5,10-13"
    to 0,1,3,5,10,11,12,13
    """
    ranges = []
    for sub in range_str.split(','):
        if '-' in sub:
            subrange = sub.split('-')
            for i in range(int(subrange[0]), int(subrange[1]) + 1):
                ranges.append(i)
        else:
            ranges.append(int(sub))
    return ranges


def get_env(pid):
    """
    Return the environment variables of a process
    """
    try:
        ps = psutil.Process(pid)
        return ps.environ()
    except psutil.NoSuchProcess:
        raise ValueError("Could not get environment for {}".format(pid))


def cgroup_gpus(job_dir, cgroups):
    if cgroups == 1:
        task_file = os.path.join(job_dir, "tasks")
    else:
        cgroup_path = os.path.join(job_dir, "gpu_probe")
        # This will create a new cgroup under the root of the job.
        # This is required for v2 since we can only add tasks to leaf cgroups
        try:
            os.mkdir(cgroup_path)
        except FileExistsError:
            pass
        task_file = os.path.join(cgroup_path, "cgroup.procs")
    try:
        res = subprocess.check_output(["get_gpus.sh", task_file]).strip().decode()
    except FileNotFoundError:
        print('get_gpus.sh not found')
        return []
    finally:
        if cgroups == 2:
            # We can remove a cgroup if no tasks are remaining inside
            os.rmdir(cgroup_path)

    gpus = []

    mig = 'MIG' in res
    for line in res.split('\n'):
        m = GPU_UUID_RE.search(line)
        if mig and m and m.group(1) == 'MIG':
            gpus.append((None, m.group()))
        elif not mig and m and m.group(1) == 'GPU':
            gpu = str(line.split()[1].rstrip(':'))
            gpus.append((gpu, m.group()))
    return gpus


def get_dcgm_field_group(handle, name, field_ids):
    """
    Create a DCGM field group, removing a stale one with the same name if it
    exists. A field group created by a previous exporter run that died without
    cleaning up can linger in the host engine until its connection is reaped,
    in which case dcgmFieldGroupCreate fails with DCGM_ST_DUPLICATE_KEY.
    """
    try:
        return pydcgm.DcgmFieldGroup(handle, name=name, fieldIds=field_ids)
    except dcgm_structs.DCGMError as e:
        if e.status != dcgm_structs.DCGM_ST_DUPLICATE_KEY:
            raise
        print("Removing stale DCGM field group '{}' left by a previous run".format(name))
        try:
            stale_id = handle.GetSystem().GetFieldGroupIdByName(name)
            if stale_id is not None:
                pydcgm.DcgmFieldGroup(dcgmHandle=handle, fieldGroupId=stale_id).Delete()
        except dcgm_structs.DCGMError as e:
            print("Could not remove stale DCGM field group '{}': {}".format(name, e))
        return pydcgm.DcgmFieldGroup(handle, name=name, fieldIds=field_ids)


class SlurmJobCollector(object):
    """
    Used by a WSGI application to collect and return stats about currently
    running slurm jobs on a node. This is using the stats from the cgroups
    created by Slurm.
    """
    def __init__(self, dcgm_update_interval=10, monitor='dcgm'):
        """
        Args:
            dcgm_update_interval (int, optional): Pooling interval in seconds used by DCGM. Defaults to 10.
            monitor (str, optional): Choose dcgm or nvml data collection. Defaults to dcgm.
        """
        # Will be auto detected by the exporter
        self.MONITOR_DCGM = False
        self.MONITOR_PYNVML = False
        self.UNSUPPORTED_FEATURES = []
        if monitor == 'dcgm':
            self.handle = pydcgm.DcgmHandle(None, 'localhost')

            self.groups = {}
            self.groups["gpu"] = pydcgm.DcgmGroup(self.handle, groupName="slurm-job-exporter-gpu", groupType=dcgm_structs.DCGM_GROUP_DEFAULT)
            self.groups["mig"] = pydcgm.DcgmGroup(self.handle, groupName="slurm-job-exporter-mig", groupType=dcgm_structs.DCGM_GROUP_DEFAULT_INSTANCES)

            # Remove MIG handling if there are no MIG devices
            if len(self.groups["mig"].GetEntities()) == 0:
                self.groups["mig"].Delete()
                del self.groups["mig"]

            # https://github.com/NVIDIA/gpu-monitoring-tools/blob/master/bindings/go/dcgm/dcgm_fields.h
            self.fieldIds_dict = {
                dcgm_fields.DCGM_FI_DEV_GPU_NAME: 'name',
                dcgm_fields.DCGM_FI_DEV_GPU_UUID: 'uuid',
                dcgm_fields.DCGM_FI_CUDA_GPU_VISIBLE_DEVICES: 'cuda_visible_devices_str',
                dcgm_fields.DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS: 'power_limit',
                dcgm_fields.DCGM_FI_DEV_BOARD_POWER_WATTS: 'power_usage',
                dcgm_fields.DCGM_FI_DEV_FB_TOTAL: 'fb_total',
                dcgm_fields.DCGM_FI_DEV_FB_USED: 'fb_used',
                dcgm_fields.DCGM_FI_DEV_GPU_UTIL: 'gpu_util',
                dcgm_fields.DCGM_FI_PROF_FP64_UTIL_RATIO: 'fp64_active',
                dcgm_fields.DCGM_FI_PROF_FP32_UTIL_RATIO: 'fp32_active',
                dcgm_fields.DCGM_FI_PROF_FP16_UTIL_RATIO: 'fp16_active',
                dcgm_fields.DCGM_FI_PROF_SM_UTIL_RATIO: 'sm_active',
                dcgm_fields.DCGM_FI_PROF_SM_OCCUPANCY_RATIO: 'sm_occupancy',
                dcgm_fields.DCGM_FI_PROF_TENSOR_UTIL_RATIO: 'tensor_active',
                dcgm_fields.DCGM_FI_PROF_DRAM_UTIL_RATIO: 'dram_active',
                dcgm_fields.DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND: 'pcie_tx_bytes',
                dcgm_fields.DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND: 'pcie_rx_bytes',
                dcgm_fields.DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND: 'nvlink_tx_bytes',
                dcgm_fields.DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND: 'nvlink_rx_bytes',
            }

            for gpu_id in pydcgm.DcgmSystemDiscovery(self.handle).GetAllSupportedGpuIds():
                device = pydcgm.dcgm_agent.dcgmGetDeviceAttributes(self.handle.handle, gpu_id)
                name = device.identifiers.deviceName
                print('Detected gpu {} with ID {}'.format(name, gpu_id))
                saved_gpu_id = gpu_id

            # We start with those and assume they are always available
            avail_metrics = {
                dcgm_fields.DCGM_FI_DEV_GPU_NAME,
                dcgm_fields.DCGM_FI_DEV_GPU_UUID,
                dcgm_fields.DCGM_FI_CUDA_GPU_VISIBLE_DEVICES,
                dcgm_fields.DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS,
                dcgm_fields.DCGM_FI_DEV_BOARD_POWER_WATTS,
                dcgm_fields.DCGM_FI_DEV_FB_TOTAL,
                dcgm_fields.DCGM_FI_DEV_FB_USED,
                dcgm_fields.DCGM_FI_DEV_GPU_UTIL,
            }
            metric_groups = pydcgm.dcgm_agent.dcgmProfGetSupportedMetricGroups(self.handle.handle, saved_gpu_id)
            for mg in metric_groups.metricGroups[:metric_groups.numMetricGroups]:
                for field in mg.fieldIds[:mg.numFieldIds]:
                    avail_metrics.add(field)
            # This is to only keep the available metrics from the set
            # of those we want
            self.used_metrics = set(self.fieldIds_dict.keys()) & avail_metrics
            print("Using metrics:")
            for metric in self.used_metrics:
                print(self.fieldIds_dict[metric])

            missing_mig_metrics = {
                dcgm_fields.DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND,
                dcgm_fields.DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND,
            }

            self.field_groups = {}
            self.field_groups["gpu"] = get_dcgm_field_group(self.handle, "slurm-job-exporter-gpu-fg", list(self.used_metrics))
            self.groups["gpu"].samples.WatchFields(self.field_groups["gpu"], dcgm_update_interval * 1000 * 1000, dcgm_update_interval * 2.0, 5)

            if "mig" in self.groups:
                self.field_groups["mig"] = get_dcgm_field_group(self.handle, "slurm-job-exporter-mig-fg", list(set(self.used_metrics) ^ missing_mig_metrics))
                self.groups["mig"].samples.WatchFields(self.field_groups["mig"], dcgm_update_interval * 1000 * 1000, dcgm_update_interval * 2.0, 5)

            self.handle.GetSystem().UpdateAllFields(True)

            print('Monitoring GPUs with DCGM with an update interval of {} seconds'.format(dcgm_update_interval))
            self.MONITOR_DCGM = True

        elif monitor == 'nvml':
            try:
                pynvml.nvmlInit()
            except (pynvml.NVMLError_LibraryNotFound, pynvml.NVMLError_DriverNotLoaded):
                pass
            else:
                self.MONITOR_PYNVML = True
                print('Monitoring GPUs with pynvml')
                self.pynvml = pynvml

    def GetLatestGpuValuesAsDict(self):
        gpus = {}

        for group in self.groups.keys():
            data = self.groups[group].samples.GetLatest_v2(self.field_groups[group]).values
            for k in data.keys():
                for v in data[k].keys():
                    data_dict = {}
                    for metric_id in data[k][v].keys():
                        if not data[k][v][metric_id].values[0].isBlank:
                            data_dict[self.fieldIds_dict[metric_id]] = data[k][v][metric_id].values[0].value
                    gpus[data_dict['uuid']] = data_dict

        return gpus

    def collect(self):
        """
        Run a collection cycle and update exported stats
        """
        metrics = {}
        metrics['gauge_memory_usage'] = GaugeMetricFamily(
            'slurm_job_memory_usage', 'Memory used by a job',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_max'] = GaugeMetricFamily(
            'slurm_job_memory_max', 'Maximum memory used by a job',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_limit'] = GaugeMetricFamily(
            'slurm_job_memory_limit', 'Memory limit of a job',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_cache'] = GaugeMetricFamily(
            'slurm_job_memory_cache', 'bytes of page cache memory',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_rss'] = GaugeMetricFamily(
            'slurm_job_memory_rss',
            'bytes of anonymous and swap cache memory (includes transparent hugepages).',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_rss_huge'] = GaugeMetricFamily(
            'slurm_job_memory_rss_huge',
            'bytes of anonymous transparent hugepages',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_mapped_file'] = GaugeMetricFamily(
            'slurm_job_memory_mapped_file',
            'bytes of mapped file (includes tmpfs/shmem)',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_active_file'] = GaugeMetricFamily(
            'slurm_job_memory_active_file',
            'bytes of file-backed memory on active LRU list',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_inactive_file'] = GaugeMetricFamily(
            'slurm_job_memory_inactive_file',
            'bytes of file-backed memory on inactive LRU list',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_memory_unevictable'] = GaugeMetricFamily(
            'slurm_job_memory_unevictable',
            'bytes of memory that cannot be reclaimed (mlocked etc)',
            labels=['user', 'account', 'slurmjobid'])

        metrics['counter_core_usage'] = CounterMetricFamily(
            'slurm_job_core_usage', 'Cpu usage of cores allocated to a job',
            labels=['user', 'account', 'slurmjobid', 'core'])

        metrics['gauge_process_count'] = GaugeMetricFamily(
            'slurm_job_process_count', 'Number of processes in a job',
            labels=['user', 'account', 'slurmjobid'])
        metrics['gauge_threads_count'] = GaugeMetricFamily(
            'slurm_job_threads_count', 'Number of threads in a job',
            labels=['user', 'account', 'slurmjobid', 'state'])

        metrics['counter_process_usage'] = CounterMetricFamily(
            'slurm_job_process_usage', 'Cpu usage of processes within a job',
            labels=['user', 'account', 'slurmjobid', 'exe'])

        if self.MONITOR_PYNVML or self.MONITOR_DCGM:
            # pynvml is used as a fallback for DCGM, both can collect GPU stats
            metrics['gauge_memory_total_gpu'] = GaugeMetricFamily(
                'slurm_job_memory_total_gpu', 'Memory available on a GPU',
                labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            metrics['gauge_memory_usage_gpu'] = GaugeMetricFamily(
                'slurm_job_memory_usage_gpu', 'Memory used by a job on a GPU',
                labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            metrics['gauge_power_limit_gpu'] = GaugeMetricFamily(
                'slurm_job_power_limit_gpu', 'Power limit for a job on a GPU in mW',
                labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            metrics['gauge_power_gpu'] = GaugeMetricFamily(
                'slurm_job_power_gpu', 'Power used by a job on a GPU in mW',
                labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            metrics['gauge_utilization_gpu'] = GaugeMetricFamily(
                'slurm_job_utilization_gpu',
                'Percent of time over the past sample period during which \
one or more kernels was executing on the GPU.',
                labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            metrics['gauge_memory_utilization_gpu'] = GaugeMetricFamily(
                'slurm_job_utilization_gpu_memory',
                'Percent of time over the past sample period during which \
global (device) memory was being read or written.',
                labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])

        if self.MONITOR_DCGM:
            # DCGM have additional metrics for GPU
            if dcgm_fields.DCGM_FI_PROF_SM_UTIL_RATIO in self.used_metrics:
                metrics['gauge_sm_active_gpu'] = GaugeMetricFamily(
                    'slurm_job_sm_active_gpu',
                    'The ratio of cycles an SM has at least 1 warp assigned (computed from the number of cycles and elapsed cycles) ',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            if dcgm_fields.DCGM_FI_PROF_SM_OCCUPANCY_RATIO in self.used_metrics:
                metrics['gauge_sm_occupancy_gpu'] = GaugeMetricFamily(
                    'slurm_job_sm_occupancy_gpu',
                    'The ratio of number of warps resident on an SM. \
(number of resident as a ratio of the theoretical maximum number of warps \
per elapsed cycle)',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            if dcgm_fields.DCGM_FI_PROF_TENSOR_UTIL_RATIO in self.used_metrics:
                metrics['gauge_tensor_gpu'] = GaugeMetricFamily(
                    'slurm_job_tensor_gpu',
                    'The ratio of cycles the tensor (HMMA) pipe is active \
(off the peak sustained elapsed cycles)',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            if dcgm_fields.DCGM_FI_PROF_FP64_UTIL_RATIO in self.used_metrics:
                metrics['gauge_fp64_gpu'] = GaugeMetricFamily(
                    'slurm_job_fp64_gpu',
                    'Ratio of cycles the fp64 pipe is active',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            if dcgm_fields.DCGM_FI_PROF_FP32_UTIL_RATIO in self.used_metrics:
                metrics["gauge_fp32_gpu"] = GaugeMetricFamily(
                    'slurm_job_fp32_gpu',
                    'Ratio of cycles the fp32 pipe is active',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            if dcgm_fields.DCGM_FI_PROF_FP16_UTIL_RATIO in self.used_metrics:
                metrics["gauge_fp16_gpu"] = GaugeMetricFamily(
                    'slurm_job_fp16_gpu',
                    'Ratio of cycles the fp16 pipe is active',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type'])
            if (dcgm_fields.DCGM_FI_PROF_NVLINK_TX_BYTES_PER_SECOND in self.used_metrics or
                    dcgm_fields.DCGM_FI_PROF_NVLINK_RX_BYTES_PER_SECOND in self.used_metrics):
                metrics["gauge_nvlink_gpu"] = GaugeMetricFamily(
                    'slurm_job_nvlink_gpu', 'Nvlink tx/rx bytes per second',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type', 'direction'])
            if (dcgm_fields.DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND in self.used_metrics or
                    dcgm_fields.DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND in self.used_metrics):
                metrics["gauge_pcie_gpu"] = GaugeMetricFamily(
                    'slurm_job_pcie_gpu', 'PCIe tx/rx bytes per second',
                    labels=['user', 'account', 'slurmjobid', 'gpu', 'gpu_type', 'direction'])

        if os.path.exists("/sys/fs/cgroup/memory"):
            cgroups = 1  # we are running cgroups v1
        else:
            cgroups = 2  # we are running cgroups v2

        if cgroups == 1:
            jobs_glob = "/sys/fs/cgroup/memory/slurm/uid_*/job_*"
        else:
            jobs_glob = "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_*"
        for job_dir in glob.glob(jobs_glob):
            job = job_dir.split('/')[-1].split('_')[1]
            uid, procs = cgroup_processes(job_dir)
            if len(procs) == 0:
                continue

            # Job is alive, we can get the stats
            user = get_username(uid)
            gpu_set = set()
            if self.MONITOR_PYNVML or self.MONITOR_DCGM:
                if cgroups == 1:
                    gpu_dir = "/sys/fs/cgroup/devices/slurm/uid_{}/job_{}".format(uid, job)
                else:
                    gpu_dir = job_dir
                gpu_set.update(cgroup_gpus(gpu_dir, cgroups))

            for proc in procs:
                # get the SLURM_JOB_ACCOUNT
                try:
                    envs = get_env(proc)
                except ValueError:
                    # Process does not have an environment, its probably gone
                    continue
                if 'SLURM_JOB_ACCOUNT' in envs:
                    account = envs['SLURM_JOB_ACCOUNT']
                    break
            else:
                # Could not find the env variables, slurm_adopt only fill the jobid
                account = "error"

            with open(os.path.join(job_dir, ('memory.usage_in_bytes' if cgroups == 1 else 'memory.current')), 'r') as f_usage:
                metrics["gauge_memory_usage"].add_metric([user, account, job], int(f_usage.read()))
            try:
                with open(os.path.join(job_dir, ('memory.max_usage_in_bytes' if cgroups == 1 else 'memory.peak')), 'r') as f_max:
                    metrics["gauge_memory_max"].add_metric([user, account, job], int(f_max.read()))
            except FileNotFoundError:
                # 'memory.peak' is only available in kernel 6.8+
                pass

            with open(os.path.join(job_dir, ('memory.limit_in_bytes' if cgroups == 1 else 'memory.max')), 'r') as f_limit:
                metrics["gauge_memory_limit"].add_metric([user, account, job], int(f_limit.read()))

            with open(os.path.join(job_dir, 'memory.stat'), 'r') as f_stats:
                stats = dict(line.split() for line in f_stats.readlines())
            if cgroups == 1:
                metrics["gauge_memory_cache"].add_metric(
                    [user, account, job], int(stats['total_cache']))
                metrics["gauge_memory_rss"].add_metric(
                    [user, account, job], int(stats['total_rss']))
                metrics["gauge_memory_rss_huge"].add_metric(
                    [user, account, job], int(stats['total_rss_huge']))
                metrics["gauge_memory_mapped_file"].add_metric(
                    [user, account, job], int(stats['total_mapped_file']))
                metrics["gauge_memory_active_file"].add_metric(
                    [user, account, job], int(stats['total_active_file']))
                metrics["gauge_memory_inactive_file"].add_metric(
                    [user, account, job], int(stats['total_inactive_file']))
                metrics["gauge_memory_unevictable"].add_metric(
                    [user, account, job], int(stats['total_unevictable']))
            else:
                metrics["gauge_memory_cache"].add_metric(
                    [user, account, job], int(stats['file']))
                metrics["gauge_memory_rss"].add_metric(
                    [user, account, job],
                    int(stats['anon']) + int(stats['swapcached']))
                metrics["gauge_memory_rss_huge"].add_metric(
                    [user, account, job], int(stats['anon_thp']))
                metrics["gauge_memory_mapped_file"].add_metric(
                    [user, account, job],
                    int(stats['file_mapped']) + int(stats['shmem']))
                metrics["gauge_memory_active_file"].add_metric(
                    [user, account, job], int(stats['active_file']))
                metrics["gauge_memory_inactive_file"].add_metric(
                    [user, account, job], int(stats['inactive_file']))
                metrics["gauge_memory_unevictable"].add_metric(
                    [user, account, job], int(stats['unevictable']))

            # get the allocated cores
            if cgroups == 1:
                cpuset_path = '/sys/fs/cgroup/cpuset/slurm/uid_{}/job_{}/cpuset.effective_cpus'.format(uid, job)
            else:
                cpuset_path = os.path.join(job_dir, 'cpuset.cpus.effective')

            with open(cpuset_path, 'r') as f_cores:
                cores = split_range(f_cores.read())

            if cgroups == 1:
                # There is no equivalent to this in cgroups v2
                with open('/sys/fs/cgroup/cpu,cpuacct/slurm/uid_{}/job_{}/cpuacct.usage_percpu'.format(uid, job), 'r') as f_usage:
                    cpu_usages = f_usage.read().split()
                    for core in cores:
                        metrics["counter_core_usage"].add_metric([user, account, job, str(core)], int(cpu_usages[core]))
            else:
                # We are running cgroups v2, we can use the cpu.stat file, but we won't get the per-core usage
                # We will fake the per-core usage by dividing the total usage by the number of cores so we can still count it
                # eBPF might be used to get the per-core usage in the future
                with open(os.path.join(job_dir, 'cpu.stat'), 'r') as f_usage:
                    core_count = len(cores)
                    cpu_stat = dict(line.split() for line in f_usage.readlines())
                    fake_usage_per_core = int(cpu_stat['usage_usec']) * 1000 / core_count  # convert to nanoseconds
                    for core in cores:
                        metrics["counter_core_usage"].add_metric([user, account, job, str(core)], fake_usage_per_core)

            processes = 0
            tasks_state = {}
            for proc in procs:
                try:
                    p = psutil.Process(proc)
                    cmdline = p.cmdline()
                except psutil.NoSuchProcess:
                    continue
                if len(cmdline) == 0:
                    # sometimes the cmdline is empty, we don't want to count it
                    continue
                if cmdline[0] == '/bin/bash':
                    if len(cmdline) > 1:
                        if '/var/spool' in cmdline[1] and 'slurm_script' in cmdline[1]:
                            # This is the bash script of the job, we don't want to count it
                            continue
                processes += 1

                for t in p.threads():
                    try:
                        pt = psutil.Process(t.id)
                        pt_status = pt.status()
                    except psutil.NoSuchProcess:
                        # The thread disappeared between the time we got the list and now
                        continue
                    if pt_status in tasks_state:
                        tasks_state[pt_status] += 1
                    else:
                        tasks_state[pt_status] = 1

            for status in tasks_state.keys():
                metrics["gauge_threads_count"].add_metric([user, account, job, status], tasks_state[status])
            metrics["gauge_process_count"].add_metric([user, account, job], processes)

            processes_sum = {}
            for proc in procs:
                # get the counter_process_usage data
                try:
                    p = psutil.Process(proc)
                    with p.oneshot():
                        exe = p.exe()
                    if os.path.basename(exe) in ['ssh', 'sshd', 'bash', 'srun']:
                        # We don't want to count them
                        continue
                    else:
                        t = p.cpu_times().user + p.cpu_times().system + p.cpu_times().children_user + p.cpu_times().children_system
                        if exe in processes_sum:
                            processes_sum[exe] += t
                        else:
                            processes_sum[exe] = t
                except psutil.NoSuchProcess:
                    continue

            # we only count the processes that used more than 60 seconds of CPU
            processes_sum_filtered = processes_sum.copy()
            for exe in processes_sum.keys():
                if processes_sum[exe] < 60:
                    del processes_sum_filtered[exe]

            for exe in processes_sum_filtered.keys():
                metrics["counter_process_usage"].add_metric([user, account, job, exe], processes_sum_filtered[exe])

            if self.MONITOR_PYNVML:
                for gpu_tuple in gpu_set:
                    # gpu_tuple[0] is the job-local cgroup index (a job's GPU is
                    # always renumbered to 0 inside its cgroup), NOT a physical
                    # NVML index — resolving the handle by that index reads the
                    # wrong card for any job whose GPU isn't physical index 0.
                    # Resolve by UUID instead (gpu_tuple[1]).
                    gpu = gpu_tuple[0]
                    gpu_uuid = gpu_tuple[1]
                    handle = self.pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode())
                    name = self.pynvml.nvmlDeviceGetName(handle)
                    if type(name) is str:
                        gpu_type = self.pynvml.nvmlDeviceGetName(handle)
                    else:
                        gpu_type = self.pynvml.nvmlDeviceGetName(handle).decode()
                    metrics["gauge_memory_total_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type],
                        int(self.pynvml.nvmlDeviceGetMemoryInfo(handle).total))
                    metrics["gauge_memory_usage_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type],
                        int(self.pynvml.nvmlDeviceGetMemoryInfo(handle).used))
                    try:
                        metrics["gauge_power_limit_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            self.pynvml.nvmlDeviceGetEnforcedPowerLimit(handle))
                        metrics["gauge_power_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            self.pynvml.nvmlDeviceGetPowerUsage(handle))
                    except self.pynvml.NVMLError_NotSupported:
                        pass
                    utils = self.pynvml.nvmlDeviceGetUtilizationRates(handle)
                    metrics["gauge_utilization_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type], utils.gpu)
                    metrics["gauge_memory_utilization_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type], utils.memory)

            if self.MONITOR_DCGM:
                dcgm_data = self.GetLatestGpuValuesAsDict()
                for gpu_tuple in gpu_set:
                    if gpu_tuple[0] is None:
                        # MIG, use the UUID of the GPU
                        gpu = gpu_tuple[1]
                    else:
                        # Full GPU, can be with dcgm or pynvml, use the gpu number
                        gpu = gpu_tuple[0]
                    gpu_uuid = gpu_tuple[1]
                    gpu_type = dcgm_data[gpu_uuid]['name']
                    # Converting DCGM data to the same format as NVML and reusing the same metrics
                    metrics["gauge_memory_total_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type],
                        int(dcgm_data[gpu_uuid]['fb_total']) * 1024 * 1024)  # convert to bytes
                    metrics["gauge_memory_usage_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type],
                        int(dcgm_data[gpu_uuid]['fb_used']) * 1024 * 1024)  # convert to bytes
                    metrics["gauge_power_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type],
                        dcgm_data[gpu_uuid]['power_usage'] * 1000)  # convert to mW
                    metrics["gauge_power_limit_gpu"].add_metric(
                        [user, account, job, str(gpu), gpu_type],
                        dcgm_data[gpu_uuid]['power_limit'] * 1000)  # convert to mW
                    if 'gpu_util' in dcgm_data[gpu_uuid]:
                        metrics["gauge_utilization_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['gpu_util'])  # already in %
                    if 'dram_active' in dcgm_data[gpu_uuid]:
                        metrics["gauge_memory_utilization_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['dram_active'] * 100)  # convert to %

                    # Convert to % to keep the same format as NVML
                    if 'sm_active' in dcgm_data[gpu_uuid]:
                        metrics["gauge_sm_active_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['sm_active'] * 100)
                    if 'sm_occupancy' in dcgm_data[gpu_uuid]:
                        metrics["gauge_sm_occupancy_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['sm_occupancy'] * 100)
                    if 'tensor_active' in dcgm_data[gpu_uuid]:
                        metrics["gauge_tensor_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['tensor_active'] * 100)
                    if 'fp64_active' in dcgm_data[gpu_uuid]:
                        metrics["gauge_fp64_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['fp64_active'] * 100)
                    if 'fp32_active' in dcgm_data[gpu_uuid]:
                        metrics["gauge_fp32_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['fp32_active'] * 100)
                    if 'fp16_active' in dcgm_data[gpu_uuid]:
                        metrics["gauge_fp16_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type],
                            dcgm_data[gpu_uuid]['fp16_active'] * 100)

                    if 'pcie_tx_bytes' in dcgm_data[gpu_uuid]:
                        metrics["gauge_pcie_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type, 'TX'],
                            dcgm_data[gpu_uuid]['pcie_tx_bytes'])
                    if 'pcie_rx_bytes' in dcgm_data[gpu_uuid]:
                        metrics["gauge_pcie_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type, 'RX'],
                            dcgm_data[gpu_uuid]['pcie_rx_bytes'])
                    if 'nvlink_tx_bytes' in dcgm_data[gpu_uuid]:
                        metrics["gauge_nvlink_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type, 'TX'],
                            dcgm_data[gpu_uuid]['nvlink_tx_bytes'])
                    if 'nvlink_rx_bytes' in dcgm_data[gpu_uuid]:
                        metrics["gauge_nvlink_gpu"].add_metric(
                            [user, account, job, str(gpu), gpu_type, 'RX'],
                            dcgm_data[gpu_uuid]['nvlink_rx_bytes'])

        yield from metrics.values()


class NoLoggingWSGIRequestHandler(WSGIRequestHandler):
    """
    Class to remove logging of WSGI
    """
    def log_message(self, format, *args):
        pass


def search_dcgm_lib(paths=[]):
    # Search the list of processes for "nv-hostengine"
    nvh_found = False
    for proc in psutil.process_iter():
        try:
            if proc.name() == 'nv-hostengine':
                nvh_found = True
                break
        except psutil.NoSuchProcess:
            continue
    if nvh_found:
        potential_paths = paths + [
            "/usr/share/datacenter-gpu-manager-*/bindings/python3/",
            "/usr/local/dcgm/bindings/python3/"
        ]
        for ppath in potential_paths:
            search_ppath = glob.glob(ppath)
            if search_ppath:
                return search_ppath[-1]
        return None


if __name__ == '__main__':
    PARSER = argparse.ArgumentParser(
        description='Promtheus exporter for jobs running with Slurm \
within a cgroup')
    PARSER.add_argument(
        '--port',
        type=int,
        default=9798,
        help='Collector http port, default is 9798')
    PARSER.add_argument(
        '--monitor',
        type=str,
        default='dcgm',
        help='GPU data monitor [dcgm|nvml], default is dcgm')
    PARSER.add_argument(
        '--dcgm-update-interval',
        type=int,
        default=10,
        help='DCGM update interval in seconds, default is 10')
    ARGS = PARSER.parse_args()

    monitor = ARGS.monitor
    if monitor == 'dcgm':
        dcgm_binding_path = search_dcgm_lib()
        cannot_import_dcgm = True
        if dcgm_binding_path is not None:
            sys.path.insert(0, dcgm_binding_path)
            try:
                import pydcgm
                import dcgm_fields
                import dcgm_structs
            except ImportError:
                del sys.path[0]
            else:
                cannot_import_dcgm = False
        if cannot_import_dcgm:
            monitor = "nvml"
            print("WARNING: --monitor=dcgm, but nv-hostengine was not running. Falling back to --monitor=nvml")

    if monitor == "nvml":
        try:
            import pynvml
        except ImportError:
            try:
                import py3nvml.py3nvml as pynvml
            except ImportError:
                monitor = None
                print("WARNING: --monitor=nvml, but neither pynvml or py3nvml could be imported. Disabling GPU monitoring.")

    APP = make_wsgi_app(SlurmJobCollector(dcgm_update_interval=ARGS.dcgm_update_interval, monitor=monitor))
    HTTPD = make_server('', ARGS.port, APP,
                        handler_class=NoLoggingWSGIRequestHandler)
    HTTPD.serve_forever()
