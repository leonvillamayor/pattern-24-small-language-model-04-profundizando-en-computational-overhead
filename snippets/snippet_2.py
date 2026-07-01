class TaskManager:
    def __init__(self, filename: str = "tasks.json"):
        self.tasks = {}
        self.filename = filename
        self.next_id = 1

    def add_task(self, title: str, description: str) -> int:
        task_id = self.next_id
        self.tasks[task_id] = {
            "title": title,
            "description": description,
            "completed": False,
        }
        self.next_id += 1
        return task_id

    def get_task(self, task_id: int) -> dict | None:
        return self.tasks.get(task_id)