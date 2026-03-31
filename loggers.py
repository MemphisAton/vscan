import os
import sys
from datetime import datetime
from logging import NOTSET, FileHandler, Formatter, Logger, StreamHandler
from pathlib import Path

from constants import LOGS_FOLDER

# Формат логов для консоли
STDOUT_LOG_FORMATTER = Formatter(
    "%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"  # убирает миллисекунды
)
# Формат логов для файла
FILE_LOG_FORMATTER = Formatter("%(asctime)s - %(name)s - %(module)s - %(levelname).3s - %(message)s")

# Выбираем последний лог-файл или создаём заглушку
log_files = list(LOGS_FOLDER.glob("*.log"))
if log_files:
    LOG_FILE_NAME = max(log_files, key=os.path.getmtime)
else:
    LOG_FILE_NAME = LOGS_FOLDER.joinpath("empty.log")  # или любой дефолт


class CustomLogger(Logger):
    """Пользовательский логгер с выводом в файл и stdout"""

    def __init__(self, name: str = Path(os.getcwd()).name, folder: Path = Path("log"), level=NOTSET, backup_count: int = 5, stdout_formatter: Formatter = None, file_formatter: Formatter = None,) -> None:
        super().__init__(name, level)

        # Установка временной метки
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # Создание папки для логов, если не существует
        if not folder.exists():
            folder.mkdir(parents=True)

        self.backup_count = backup_count
        self.filename = f"{name}_{timestamp}.log"
        self.filepath = folder / self.filename

        # Форматтеры по умолчанию
        if stdout_formatter is None:
            stdout_formatter = STDOUT_LOG_FORMATTER
        if file_formatter is None:
            file_formatter = FILE_LOG_FORMATTER

        # Настройка stdout логгера
        stream_handler = StreamHandler(sys.stdout)
        stream_handler.setFormatter(stdout_formatter)

        # Настройка файлового логгера
        file_handler = FileHandler(filename=self.filepath, encoding="utf-8")
        file_handler.setFormatter(file_formatter)

        # Логгер для вывода в stdout
        self.stream_logger = Logger(f"{name}-stdout", level)
        self.stream_logger.addHandler(stream_handler)
        self.stream_logger.propagate = False

        # Логгер для вывода в файл
        self.file_logger = Logger(name, level)
        self.file_logger.addHandler(file_handler)
        self.file_logger.propagate = False

        # Удаление старых логов
        self.delete_old_logs(folder)

    def start_msg(self):
        """Логирует старт задачи"""
        msg = "Start task"
        self.stream_logger.info(msg)
        self.file_logger.info(msg)

    def finish_msg(self):
        """Логирует завершение задачи"""
        msg = "Task finished"
        self.stream_logger.info(msg)
        self.file_logger.info(msg)

    def debug(self, msg, stdout=True, file=True):
        """Логирует отладочное сообщение"""
        if stdout:
            self.stream_logger.debug(msg)
        if file:
            self.file_logger.debug(msg)

    def info(self, msg, stdout=True, file=True):
        """Логирует информационное сообщение"""
        if stdout:
            self.stream_logger.info(msg)
        if file:
            self.file_logger.info(msg)

    def warning(self, msg, stdout=True, file=True):
        """Логирует предупреждение"""
        if stdout:
            self.stream_logger.warning(msg)
        if file:
            self.file_logger.warning(msg)

    def error(self, msg, stdout=True, file=True):
        """Логирует сообщение об ошибке"""
        if stdout:
            self.stream_logger.error(msg)
        if file:
            self.file_logger.error(msg)

    def exception(self, msg, stdout=False, file=True):
        """Логирует исключение (с трассировкой)"""
        if stdout:
            self.stream_logger.exception(msg)
        if file:
            self.file_logger.exception(msg)

    def delete_old_logs(self, folder: Path):
        """Удаляет старые лог-файлы, если их больше, чем backup_count"""
        log_files = sorted(folder.glob(f"{self.name}_*.log"), key=os.path.getmtime, reverse=True)
        for old_file in log_files[self.backup_count:]:
            old_file.unlink()


# Глобальный логгер, используемый во всей системе
global_logger = CustomLogger(folder=LOGS_FOLDER, backup_count=5)
