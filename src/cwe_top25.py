"""MITRE CWE Top-25 reference list.

We use the 2023 MITRE Top-25 list because the MegaVul collection window
substantially predates the 2024 update; using the 2023 list keeps the
label space stable across the dataset's collection period.

The 2023 list is documented at:
    https://cwe.mitre.org/top25/archive/2023/2023_top25_list.html
"""

# Ordered exactly as published by MITRE (rank -> CWE)
TOP25_CWE_2023 = [
    "CWE-787",  # 1.  Out-of-bounds Write
    "CWE-79",   # 2.  Cross-site Scripting (XSS)
    "CWE-89",   # 3.  SQL Injection
    "CWE-416",  # 4.  Use After Free
    "CWE-78",   # 5.  OS Command Injection
    "CWE-20",   # 6.  Improper Input Validation
    "CWE-125",  # 7.  Out-of-bounds Read
    "CWE-22",   # 8.  Path Traversal
    "CWE-352",  # 9.  Cross-Site Request Forgery (CSRF)
    "CWE-434",  # 10. Unrestricted Upload of File with Dangerous Type
    "CWE-862",  # 11. Missing Authorization
    "CWE-476",  # 12. NULL Pointer Dereference
    "CWE-287",  # 13. Improper Authentication
    "CWE-190",  # 14. Integer Overflow or Wraparound
    "CWE-502",  # 15. Deserialization of Untrusted Data
    "CWE-77",   # 16. Command Injection
    "CWE-119",  # 17. Improper Restriction of Operations within the Bounds of a Memory Buffer
    "CWE-798",  # 18. Use of Hard-coded Credentials
    "CWE-918",  # 19. SSRF
    "CWE-306",  # 20. Missing Authentication for Critical Function
    "CWE-362",  # 21. Race Condition
    "CWE-269",  # 22. Improper Privilege Management
    "CWE-94",   # 23. Code Injection
    "CWE-863",  # 24. Incorrect Authorization
    "CWE-276",  # 25. Incorrect Default Permissions
]

TOP25_SET = set(TOP25_CWE_2023)


def is_top25(cwe_id: str) -> bool:
    """Return True if `cwe_id` is in the MITRE Top-25 (2023)."""
    return cwe_id in TOP25_SET
