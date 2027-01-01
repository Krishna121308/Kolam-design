# Setup, Docker and CI

Run these in the repository root.

## 1. Environment file (optional)
Copy `.env.example` to `.env` and set `SECRET_KEY`. `.env` is git-ignored.

## 2. Secret check before pushing
```
git grep -n -i -E "api[_-]?key|secret|password|token" -- . ":!*.md" ":!.env.example"
```
If a Flask `secret_key` is hardcoded, read it from `os.environ` instead.

## 3. Docker
```
docker compose up --build
```
Open http://localhost:5000/, /analyze and /label.

## 4. CI
`.github/workflows/ci.yml` runs the tests and a Docker build on pull requests and on pushes to `main` and `mlops`.
Work on a branch, open a pull request and merge after the checks pass. Each person commits their own work under their own account.
