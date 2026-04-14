import re
import pandas as pd
from sklearn.model_selection import train_test_split


def remove_empty_lines(text):
    """利用正则表达式删除无用的空行"""
    return re.sub(r'^$\n', '', text, flags=re.MULTILINE)


def remove_comments(text):
    """利用正则表达式删除无用的注释"""
    def replacer(match):
        s = match.group(0)
        if s.startswith('/'):
            return " "  # note: a space and not an empty string
        else:
            return s

    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
        re.DOTALL | re.MULTILINE
    )
    return re.sub(pattern, replacer, text)


def remove_line_end_space(text):
    """利用正则表达式删除行无用的空格"""
    def replacer(match):
        s = match.group(0)
        if s.startswith('/'):
            return " "  # note: a space and not an empty string
        else:
            return s

    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
        re.DOTALL | re.MULTILINE
    )
    return re.sub(pattern, replacer, text)


# C++关键字
keywords = frozenset({
    "asm", "auto", "bool", "break", "case", "catch", "char", "class", "const", "const_cast", "continue", "default",
    "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float", "for",
    "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "operator", "private", "protected",
    "public", "register", "reinterpret_cast", "return", "short", "signed", "sizeof", "static", "static_cast", "struct",
    "switch", "template", "this", "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while"
})

# 操作符集合1，占1个字符
operators1 = {
    '(', ')', '[', ']', '.', '+', '-', '*', '&', '/', '%', '<', '>', '^', '|',
    '=', ',', '?', ':', ';', '{', '}', '!', '~'
}

# 操作符集合2，占2个字符
operators2 = {
    '->', '++', '--', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||',
    '+=', '-=', '*=', '/=', '%=', '&=', '^=', '|='
}

# 操作符集合3，占3个字符
operators3 = {'<<=', '>>='}

# 主函数名
main_set = frozenset({'main'})

# 主函数参数
main_args = frozenset({'argc', 'argv'})

# 函数名和符号表示之间的字典，而函数的符号表示是FUN函数号
fun_to_symbols = dict()
# 变量名和符号表示之间的字典，而变量的符号表示是VAR变量号
var_to_symbols = dict()


def symbolization(code: str):
    """对一行代码进行符号化，即将函数名替换成FUN，将变量名替换成VAR"""
    # 用于查找候选函数名的正则表达式
    rx_fun = re.compile(r'\b([_A-Za-z]\w*)\b(?=\s*\()')
    # 用于捕获候选变量名的正则表达式
    rx_var = re.compile(r'\b([_A-Za-z]\w*)\b(?:(?=\s*\w+\()|(?!\s*\w+))(?!\s*\()')

    clean_str_code = re.sub(r'".*?"', '""', code)  # 将非空字符串替换成空字符串
    clean_char_code = re.sub(r"'.*?'", "''", clean_str_code)  # 将非空字符替换成空字符
    symbolized_code = re.sub(r'[^\x00-\x7f]', r'', clean_char_code)  # 将非ascii码字符替换成空字符

    fun_list = rx_fun.findall(symbolized_code)  # 代码中包含的所有函数名
    var_list = rx_var.findall(symbolized_code)  # 代码中包含的所有变量名

    """将每个用户自定义的函数名替换成FUN函数号"""
    for fun_name in fun_list:
        # 如果函数不是内置函数也不是关键字，说明是用户自定义的函数
        if len({fun_name}.difference(main_set)) != 0 and len({fun_name}.difference(keywords)) != 0:
            if fun_name not in fun_to_symbols.keys():  # 说明字典中没有该函数名
                fun_to_symbols[fun_name] = 'FUN' + str(len(fun_to_symbols))

            # 利用符号将代码中的函数名替换，需要确保只替换函数名，使用正向展望
            symbolized_code = re.sub(r'\b(' + fun_name + r')\b(?=\s*\()', fun_to_symbols[fun_name], symbolized_code)

    """将每个用户自定义的变量名替换成VAR函数号"""
    for var_name in var_list:
        # 如果变量不是内置函数也不是关键字，说明是用户自定义的变量名
        if len({var_name}.difference(main_args)) != 0 and len({var_name}.difference(keywords)) != 0:
            if var_name not in var_to_symbols.keys():  # 说明字典中没有该变量名
                var_to_symbols[var_name] = 'VAR' + str(len(var_to_symbols))

            # 利用符号将代码中的变量名替换，需要确保只替换变量名，使用反向展望
            symbolized_code = re.sub(r'\b(' + var_name + r')\b(?:(?=\s*\w+\()|(?!\s*\w+))(?!\s*\()',
                                     var_to_symbols[var_name], symbolized_code)

    return symbolized_code


def split_token_sequence(symbolized_code: str):
    """将一行符号化后的代码转成对应的token序列"""
    token_sequence = list()
    index = 0  # 当前处理到这行代码的第index个字符
    token = list()  # 一个标记包含的所有字符
    while index < len(symbolized_code):
        if symbolized_code[index] == ' ':  # 如果遇到的是空格
            token_sequence.append(''.join(token).strip())  # 此时的token进行合并
            token_sequence.append(symbolized_code[index].strip())
            token.clear()  # 清空token中的内容
            index += 1  # 1个字符后
        elif index + 3 < len(symbolized_code) and symbolized_code[index: index + 3] in operators3:  # 如果遇到操作符集3中的符号
            token_sequence.append(''.join(token).strip())  # 此时的token进行合并
            token_sequence.append(symbolized_code[index: index + 3].strip())
            token.clear()  # 清空token中的内容
            index += 3  # 3个字符后
        elif index + 2 < len(symbolized_code) and symbolized_code[index: index + 2] in operators2:  # 如果遇到操作符集2中的符号
            token_sequence.append(''.join(token).strip())  # 此时的token进行合并
            token_sequence.append(symbolized_code[index: index + 2].strip())
            token.clear()  # 清空token中的内容
            index += 2  # 2个字符后
        elif symbolized_code[index] in operators1:  # 如果遇到操作符集1中的符号
            token_sequence.append(''.join(token).strip())  # 此时的token进行合并
            token_sequence.append(symbolized_code[index].strip())
            token.clear()  # 清空token中的内容
            index += 1  # 1个字符后
        else:
            token.append(symbolized_code[index])  # 提取单个字符
            index += 1  # 1个字符后

    if len(token) != 0:  # 说明此时还有token字符
        token_sequence.append(''.join(token).strip())  # 将此时的token内容合并
        token.clear()

    # 将列表中的空字符或空格过滤掉并合并到列表中
    token_sequence = list(filter(lambda c: (c != '' and c != ' '), token_sequence))
    return token_sequence


def tokenize(s):
    """对单行字符串进行分词处理"""
    spec_char = re.compile(r"[^a-zA-Z0-9\s]")  # 匹配任何非字母、非数字、非空白符的字符
    camelcase = re.compile(r".+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)")  # 用来识别驼峰命名法字符串中每个单词的边界
    spec_split = re.split(spec_char, s)
    space_split = " ".join(spec_split).split()

    def camel_case_split(identifier):
        return [i.group(0) for i in re.finditer(camelcase, identifier)]

    camel_split = [i for j in [camel_case_split(i) for i in space_split] for i in j]
    remove_single = [i for i in camel_split if len(i) > 1]
    return " ".join(remove_single)


def split_dataset(df: pd.DataFrame):
    """按 train : valid : test = 8 : 1 : 1的比例划分 训练集、验证集、测试集"""
    x = df["id"]  # 文件号
    y = df["target"]  # 标签，0：无缺陷，1：有缺陷

    train_ratio, valid_ratio, test_ratio = 0.8, 0.1, 0.1

    """按 8 : 2 拆分 训练集 : 验证集+测试集"""
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=1 - train_ratio, random_state=42, stratify=y
    )
    """按 1 : 1 拆分 验证集 : 测试集"""
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_test, y_test, test_size=test_ratio / (test_ratio + valid_ratio), random_state=42, stratify=y_test
    )

    """转为集合"""
    x_train = set(x_train)
    x_valid = set(x_valid)
    x_test = set(x_test)

    def id_to_partition(id):  # 根据id所属集合确定该项所属子集
        if id in x_train:
            return "train"
        if id in x_valid:
            return "valid"
        if id in x_test:
            return "test"

    df["partition"] = df["id"].apply(lambda x: id_to_partition(x))
    df = df.sample(frac=1, random_state=42)  # 打乱顺序
    return df