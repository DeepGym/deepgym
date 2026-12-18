# Group Anagrams

Given an array of strings, group the anagrams together. You can return the answer in any order.

## Function Signature

```python
def group_anagrams(strs: list[str]) -> list[list[str]]:
```

## Parameters
- `strs` — a list of lowercase strings

## Returns
- A list of groups, where each group is a list of anagrams.

## Examples

```
group_anagrams(["eat","tea","tan","ate","nat","bat"])
-> [["ate","eat","tea"], ["bat"], ["nat","tan"]]
```
