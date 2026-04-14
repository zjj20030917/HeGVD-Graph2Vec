from pathlib import Path


def project_dir() -> Path:
    """项目所在目录"""
    return Path(__file__).parent.parent


def get_Dataset_dir() -> Path:
    """外部数据集所在目录"""
    return project_dir().parent / "Dataset"


def joern_dir() -> Path:
    """joern解析工具所在文件夹"""
    return project_dir() / "joern-cli"


def external_dir() -> Path:
    """外部资源所在文件夹"""
    return project_dir() / "external"


def get_func_graph_script_path() -> Path:
    """get_func_graph.sc脚本文件，用于将函数解析成图"""
    return external_dir() / "get_func_graph.sc"


def get_sensiAPI_txt_path() -> Path:
    """包含敏感API的txt文件"""
    return external_dir() / "sensiAPI.txt"






