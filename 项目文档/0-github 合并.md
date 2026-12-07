# 1. 结束未完成的 merge（冲突已解决，直接提交）

```bash


git commit -m "$(cat <<'EOF'
Merge remote-tracking branch 'origin/main'
EOF
)"


```

# 2. 再推送
```bash


git push


```