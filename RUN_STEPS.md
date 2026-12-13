# Steps 1-3: run these in your repo root

## 1. Copy files in
Copy Dockerfile, .dockerignore, docker-compose.yml, .env.example and
.github/workflows/ci.yml into the repo root. Merge .gitignore.additions into .gitignore.

## 2. Secret check (screenshot this for Slide 2)
git grep -n -i -E "api[_-]?key|secret|password|token" -- . ":!*.md" ":!.env.example"
# If a Flask secret_key is hardcoded, change it to: os.environ.get("SECRET_KEY", "dev-only")

## 3. Docker (screenshot this for Slide 2)
docker compose up --build
# open http://localhost:5000/  and  /analyze  and  /label

## 4. CI on a branch (Mansi does this, so history shows her + a branch)
git checkout -b ci-setup
git add .github/workflows/ci.yml
git commit -m "Add GitHub Actions CI: pytest and docker build"
git push -u origin ci-setup
# open a pull request on GitHub, wait for green check, then merge. Screenshot the Actions tab.
