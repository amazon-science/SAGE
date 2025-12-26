class GroundTruthProxy:
    """Proxy for ground truth data"""

    def __init__(self, gt_data: dict):
        self._data = gt_data or {}

    @property
    def required_apis(self):
        return set(self._data.get("required_apis", []))

    @property
    def required_apps(self):
        return self._data.get("required_apps", [])

    @property
    def metadata(self):
        return self._data.get("metadata", {})

    @property
    def answer(self):
        return self._data.get("answer")


class TaskProxy:
    """Proxy object that mimics world.task with all captured data"""

    def __init__(self, task_data: dict):
        self._data = task_data

    @property
    def instruction(self):
        return self._data["instruction"]

    @property
    def supervisor(self):
        return self._data["supervisor"]

    @property
    def datetime(self):
        return self._data["datetime"]

    @property
    def allowed_apps(self):
        return self._data["allowed_apps"]

    @property
    def app_descriptions(self):
        return self._data["app_descriptions"]

    @property
    def api_docs(self):
        return self._data["api_docs"]

    @property
    def ground_truth(self):
        gt_data = self._data.get("ground_truth")
        if gt_data:
            return GroundTruthProxy(gt_data)
        return None


class AppWorldProxy:
    """
    Proxy for a single AppWorld subprocess. Supports dot access to all task
    metadata, and explicit protocol for execution, completion, and evaluation.
    """

    def __init__(self, task_id, command_queue, response_queue, task_info):
        self.task_id = task_id
        self.command_queue = command_queue
        self.response_queue = response_queue
        self.task = TaskProxy(task_info)

    def execute(self, code: str) -> str:
        self.command_queue.put({"action": "execute", "code": code})
        result = self.response_queue.get()
        if result["status"] == "success":
            return result["output"]
        else:
            raise Exception(result.get("error", "Unknown error"))

    def task_completed(self) -> bool:
        self.command_queue.put({"action": "task_completed"})
        result = self.response_queue.get()
        return result.get("completed", False)

    def evaluate(self):
        self.command_queue.put({"action": "evaluate"})
        result = self.response_queue.get()
        if result["status"] == "success":
            return result["evaluation"]
        else:
            raise Exception(result.get("error", "Evaluation failed"))
            
