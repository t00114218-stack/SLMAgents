#!/usr/bin/env python3
import re

test_sql = "SELECT DISTINCT T1.School FROM schools AS T1 INNER JOIN frpm AS T2 ON T1.CDSCode = T2.CDSCode INNER JOIN satscores ON T2.CDSCode = satscores.cds WHERE T1.`Magnet` = 1 OR satscores`.`NumGE1500` > 500"

def fix_dot_backticks(sql):
    repaired = sql
    repaired = re.sub(r'([a-zA-Z0-9_]+)`+\.`+([a-zA-Z0-9_]+)`*', r'\1.\2', repaired)
    repaired = re.sub(r'([a-zA-Z0-9_]+)`+\.([a-zA-Z0-9_]+)`*', r'\1.\2', repaired)
    repaired = re.sub(r'([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)`+', r'\1.\2', repaired)
    return repaired

print("BEFORE:", test_sql)
print("AFTER :", fix_dot_backticks(test_sql))
