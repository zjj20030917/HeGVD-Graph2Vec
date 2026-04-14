import re
import numpy as np
import pandas as pd

from util.code_util import tokenize, split_token_sequence

"""
三种节点：
    数据类型节点：变量声明、常量定义、数组和对象初始化
    控制类型节点：条件语句、循环结构、跳转语句
    结构类型节点：函数调用、类方法调用、模块导入、代码块划分、空白行和注释
"""

"""数据节点对应的标签列表"""
data_labels = ["LOCAL", "ASSIGNMENT"]
"""控制节点对应的标签列表"""
control_labels = ["CONTROL_STRUCTURE"]
"""结构节点对应的标签列表"""
structure_labels = ["METHOD", "METHOD_PARAMETER_IN", "METHOD_PARAMETER_OUT", "METHOD_RETURN", "BLOCK", "CALL", "UNKNOWN"]

# C++关键字
keywords = frozenset({
    "asm", "auto", "bool", "break", "case", "catch", "char", "class", "const", "const_cast", "continue", "default",
    "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
    "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "operator", "private", "protected",
    "public", "register", "reinterpret_cast", "return", "short", "signed", "sizeof", "static", "static_cast", "struct",
    "switch", "template", "this", "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while"
})


# 算术运算符
arithmetic_operators = ['+', '-', '*', '/', '%', '++', '--']

# 关系运算符
relation_operators = ['==', '!=', '>', '>=', '<', "<="]

# 逻辑运算符
logical_operators = ['&&', '||', '!']

# 位运算符
bit_operators = ['&', '|', '~', '^', '<<', '>>']

# 赋值运算符
assignment_operators = ["=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "^=", "|="]

# 其他运算符
other_operators = ["(", ")", "[", "]", "{", "}", ".", ",", "?", ":", ";", "->"]

# 所有运算符
operators = arithmetic_operators + relation_operators + logical_operators + bit_operators + assignment_operators + other_operators


def get_node_type(data: pd.DataFrame):
    """根据该行代码的csv数据，判定节点类型"""
    types = list()
    for _, row in data.iterrows():
        label = row["_label"]  # 该行csv数据对应的标签
        if label in data_labels:  # 数据类型节点
            types.append("data")
        if label in control_labels:  # 控制类型节点
            types.append("control")
        if label in structure_labels:  # 结构类型节点
            types.append("structure")

    """这里的优先级定义为：control > data > structure"""
    if "control" in types:
        return "control"
    if "data" in types:
        return "data"
    if "structure" in types:
        return "structure"

    return "structure"


class Node:
    """基础节点"""

    def __init__(self, code: str):
        self.code = code  # 该行代码

        """三种属性共有的属性"""
        self.keywords = list()  # 关键字列表
        self.operators = list()  # 符号列表
        self.code_length = 0  # 有效代码长度
        self.code_indent = 0  # 代码行前面的缩进
        self.arithmetic_operators_count = 0  # 算术运算符的数量
        self.relation_operators_count = 0  # 关系运算符的数量
        self.logical_operators_count = 0  # 逻辑运算符的数量
        self.bit_operators_count = 0  # 位运算符的数量
        self.assignment_operators_count = 0  # 赋值运算符的数量
        self.other_operators_count = 0  # 其他运算符的数量

        """提取的属性向量"""
        self.attribute_vector = list()
        """提取的doc2vec向量"""
        self.doc2vec_vector = list()
        """提取的infercode向量"""
        self.infercode_vector = list()

    def __str__(self):
        return f"(code):{self.code}"

    def build_code_length(self):
        """代码长度"""
        return len(self.code.strip())

    def build_code_indent(self):
        """代码缩进"""
        indent = 0
        for c in self.code:
            if c == ' ':
                indent += 1
            else:
                break
        return int(indent / 4)

    def build_keywords_and_operators(self):
        """拆分成单词序列后包含的属性"""
        token_sequence = split_token_sequence(self.code.strip())
        for token in token_sequence:
            if token in keywords:
                self.keywords.append(token)
            if token in operators:
                self.operators.append(token)
        """统计各种符号出现的次数"""
        for operator in self.operators:
            if operator in arithmetic_operators:  # 算术运算符
                self.arithmetic_operators_count += 1
            elif operator in relation_operators:  # 关系运算符
                self.relation_operators_count += 1
            elif operator in logical_operators:  # 逻辑运算符
                self.logical_operators_count += 1
            elif operator in bit_operators:  # 位运算符
                self.bit_operators_count += 1
            elif operator in assignment_operators:  # 赋值运算符
                self.assignment_operators_count += 1
            else:  # 其他运算符
                self.other_operators_count += 1

    def build_common_attribute_vector(self):
        """构建共有属性向量"""
        self.attribute_vector.append(float(self.code_length))  # 代码长度
        self.attribute_vector.append(float(self.code_indent))  # 代码缩进
        self.attribute_vector.append(float(len(self.keywords)))  # 关键字数量
        self.attribute_vector.append(float(self.arithmetic_operators_count))  # 算术运算符数量
        self.attribute_vector.append(float(self.relation_operators_count))  # 关系运算符数量
        self.attribute_vector.append(float(self.logical_operators_count))  # 逻辑运算符数量
        self.attribute_vector.append(float(self.bit_operators_count))  # 位运算符数量
        self.attribute_vector.append(float(self.assignment_operators_count))  # 赋值运算符数量
        self.attribute_vector.append(float(self.other_operators_count))  # 其他运算符数量


class DataNode(Node):
    """数据类型节点"""

    def __init__(self, code: str):
        super().__init__(code)
        """代码长度"""
        self.code_length = self.build_code_length()
        """代码缩进"""
        self.code_indent = self.build_code_indent()
        """关键字和符号列表"""
        self.build_keywords_and_operators()
        """数据类型节点包含的属性"""
        self.description = ""  # 节点描述：变量定义，变量赋值
        self.variables = list()  # 这一行代码中涉及到的变量列表

    def __str__(self):
        return "DataNode:" + "\n" \
            + f"code: {self.code.rstrip()}" + "\n" \
            + f"code length: {self.code_length}" + "\n" \
            + f"code indent: {self.code_indent}" + "\n" \
            + f"keywords: {self.keywords}" + "\n" \
            + f"operators: {self.operators}" + "\n" \
            + f"description: {self.description}" + "\n" \
            + f"variables: {self.variables}"

    def build_attribute(self, data: pd.DataFrame):
        """提取属性"""
        """节点描述"""
        local_node = any(row["_label"] == "LOCAL" for _, row in data.iterrows())  # 判断是否为变量定义节点
        self.description = "Definition" if local_node else "Assignment"  # 有local节点说明是定义，反之是赋值
        """变量列表"""
        variables_set = set(
            [row["name"] for _, row in data.iterrows() if row["_label"] == "IDENTIFIER" or row["_label"] == "LOCAL"]
        )
        self.variables = list(variables_set)

    def build_attribute_vector(self, word2vec_model):
        """构建属性向量"""
        self.build_common_attribute_vector()  # 9
        """处理特有属性"""
        keywords_embedding = word2vec_model.get_word2vec_embedding(self.keywords)
        variables_embedding = word2vec_model.get_word2vec_embedding(self.variables)
        description_embedding = word2vec_model.get_word2vec_embedding(self.description)
        self.attribute_vector.extend(keywords_embedding.tolist())  # 30
        self.attribute_vector.extend(variables_embedding.tolist())  # 30
        self.attribute_vector.extend(description_embedding.tolist())  # 30

    def get_words(self):
        return [self.keywords, self.variables, self.description]


class ControlNode(Node):
    """控制类型节点"""

    def __init__(self, code: str):
        super().__init__(code)
        """代码长度"""
        self.code_length = self.build_code_length()
        """代码缩进"""
        self.code_indent = self.build_code_indent()
        """关键字和符号列表"""
        self.build_keywords_and_operators()
        """控制类型节点包含的属性"""
        self.description = ""  # 节点描述：判断语句，循环语句，返回语句，跳转语句
        self.condition = list()  # 控制条件

    def __str__(self):
        return "ControlNode:" + "\n" \
            + f"code: {self.code.rstrip()}" + "\n" \
            + f"code length: {self.code_length}" + "\n" \
            + f"code indent: {self.code_indent}" + "\n" \
            + f"keywords: {self.keywords}" + "\n" \
            + f"operators: {self.operators}" + "\n" \
            + f"description: {self.description}" + "\n" \
            + f"condition: {self.condition}"

    def build_attribute(self, data: pd.DataFrame):
        """提取属性"""
        """节点描述"""
        keyword = [row["controlStructureType"].lower() for _, row in data.iterrows() if row["_label"] == "CONTROL_STRUCTURE"][0]
        if keyword in ["if", "else", "switch", "case"]:  # 判断语句
            self.description = "Judgement"
        elif keyword in ["for", "while"]:  # 循环语句
            self.description = "Loop"
        elif keyword in ["goto", "break", "continue", "return"]:  # 跳转语句
            self.description = "Jump"
        """控制条件"""
        condition = " ".join(
            [row["code"] for _, row in data.iterrows() if row["_label"] == "CONTROL_STRUCTURE"]
        )
        self.condition = tokenize(condition).split(" ")

    def build_attribute_vector(self, word2vec_model):
        """处理共有属性"""
        self.build_common_attribute_vector()  # 9
        """处理特有属性"""
        keywords_embedding = word2vec_model.get_word2vec_embedding(self.keywords)
        condition_embedding = word2vec_model.get_word2vec_embedding(self.condition)
        description_embedding = word2vec_model.get_word2vec_embedding(self.description)
        self.attribute_vector.extend(keywords_embedding.tolist())  # 30
        self.attribute_vector.extend(condition_embedding.tolist())  # 30
        self.attribute_vector.extend(description_embedding.tolist())  # 30

    def get_words(self):
        return [self.keywords, self.condition, self.description]


class StructureNode(Node):
    """结构类型节点"""

    def __init__(self, code: str):
        super().__init__(code)
        """代码长度"""
        self.code_length = self.build_code_length()
        """代码缩进"""
        self.code_indent = self.build_code_indent()
        """关键字和符号列表"""
        self.build_keywords_and_operators()
        """结构类型节点包含的属性"""
        self.description = ""  # 节点描述：括号，空白行，调用函数，方法定义，未知
        self.functions = list()  # 这一行代码中涉及到的函数列表

    def __str__(self):
        return "StructureNode:" + "\n" \
            + f"code: {self.code.rstrip()}" + "\n" \
            + f"code length: {self.code_length}" + "\n" \
            + f"code indent: {self.code_indent}" + "\n" \
            + f"keywords: {self.keywords}" + "\n" \
            + f"operators: {self.operators}" + "\n" \
            + f"description: {self.description}" + "\n" \
            + f"functions: {self.functions}"

    def build_attribute(self, data: pd.DataFrame):
        """提取属性"""
        """节点描述"""
        call = any(row["_label"] == "CALL" for _, row in data.iterrows())  # 判断是否为函数调用节点
        method = any("METHOD" in row["_label"] for _, row in data.iterrows())  # 判断是否为方法定义节点
        if self.code_length == 0:  # 空白行
            self.description = "Blank"
        elif self.code_length == 1:  # 括号
            self.description = "Bracket"
        elif call:  # 调用方法的节点
            self.description = "Call"
        elif method:  # 定义函数的节点
            self.description = "Function"
        else:  # 未能识别的节点
            self.description = "Unknown"
        """函数列表"""
        functions_set = set(
            [row["name"].replace("<operator>.", "") for _, row in data.iterrows() if row["_label"] == "CALL"]
        )
        self.functions = list(functions_set)

    def build_attribute_vector(self, word2vec_model):
        """处理共有属性"""
        self.build_common_attribute_vector()  # 9
        """处理特有属性"""
        keywords_embedding = word2vec_model.get_word2vec_embedding(self.keywords)
        functions_embedding = word2vec_model.get_word2vec_embedding(self.functions)
        description_embedding = word2vec_model.get_word2vec_embedding(self.description)
        self.attribute_vector.extend(keywords_embedding.tolist())  # 30
        self.attribute_vector.extend(functions_embedding.tolist())  # 30
        self.attribute_vector.extend(description_embedding.tolist())  # 30

    def get_words(self):
        return [self.keywords, self.functions, self.description]