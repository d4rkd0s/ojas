## Split sizes and class balance

| Split | Task | Items | Groups | Answers | Ambiguous |
|---|---|---|---|---|---|
| train | gate | 17,012 | 4,700 | no 7857, yes 7857, Ambiguous Input 1298 | 7.6 % |
| train | change-type | 1,063 | 1,063 | Ambiguous Input 159, chore 155, build 154, test 151, bugfix 124, feature 104, security 97, perf 90, refactor 21, docs 8 | 15.0 % |
| train | risk-level | 600 | 600 | medium 225, high 146, low 139, Ambiguous Input 90 | 15.0 % |
| val | gate | 917 | 250 | yes 417, no 417, Ambiguous Input 83 | 9.0 % |
| val | change-type | 51 | 51 | feature 11, bugfix 10, test 9, Ambiguous Input 7, perf 6, security 6, chore 1, refactor 1 | 13.7 % |
| val | risk-level | 25 | 25 | low 17, high 5, Ambiguous Input 3 | 12.0 % |
| test | gate | 1,695 | 465 | yes 780, no 780, Ambiguous Input 135 | 8.0 % |
| test | change-type | 116 | 116 | build 25, perf 21, Ambiguous Input 17, security 17, feature 15, chore 12, test 4, bugfix 3, docs 1, refactor 1 | 14.7 % |
| test | risk-level | 15 | 15 | high 9, medium 4, Ambiguous Input 2 | 13.3 % |

Total kept: **21,494** of 41,265 candidates.

## Length (SmolLM2 tokens of `text`)

| Tokens | Items |
|---|---|
| <100 | 511 |
| 100-199 | 3,824 |
| 200-399 | 9,580 |
| 400-799 | 6,006 |
| 800-1199 | 1,121 |
| 1200-1599 | 309 |
| 1600-1999 | 98 |
| 2000+ | 45 |

Mean 391.2 tokens.

## Filter and agreement statistics

| Dropped because | Items |
|---|---|
| teachers disagree with each other or the writer | 13,951 |
| designed ambiguous but teachers agreed | 2,166 |
| too long | 35 |
| exact duplicate | 1 |
| near-duplicate artifact (group dropped) | 3 |
| ambiguous above cap | 400 |
| gate yes/no balancing | 3,215 |

| Teacher | Agrees with the writer's intended answer (clear items) |
|---|---|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | 77.0 % |
| allenai/Olmo-3-7B-Instruct | 73.6 % |
| ibm-granite/granite-4.0-micro | 72.8 % |

| Teacher pair | Same top option (all candidates) |
|---|---|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ / allenai/Olmo-3-7B-Instruct | 81.2 % |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ / ibm-granite/granite-4.0-micro | 86.7 % |
| allenai/Olmo-3-7B-Instruct / ibm-granite/granite-4.0-micro | 78.5 % |

| Task / intended answer | Candidates | Kept by the unanimity filter |
|---|---|---|
| change-type / bugfix | 253 | 54.2 % |
| change-type / build | 211 | 84.8 % |
| change-type / chore | 205 | 82.0 % |
| change-type / designed ambiguous | 372 | 75.3 % |
| change-type / docs | 275 | 3.3 % |
| change-type / feature | 239 | 54.4 % |
| change-type / perf | 237 | 49.4 % |
| change-type / refactor | 264 | 8.7 % |
| change-type / security | 239 | 50.2 % |
| change-type / test | 258 | 63.6 % |
| gate / designed ambiguous | 3,554 | 42.7 % |
| gate / no | 17,057 | 53.2 % |
| gate / yes | 15,256 | 80.6 % |
| risk-level / designed ambiguous | 437 | 91.1 % |
| risk-level / high | 789 | 20.3 % |
| risk-level / low | 824 | 18.9 % |
| risk-level / medium | 795 | 28.8 % |

## Sample rows

**g003034-4** (gate, test run output) → `yes`

```text
Is the Express server loaded from /src/app.js?

2023-10-05T14:30:55.123Z [INFO] Starting Node.js application
2023-10-05T14:30:55.124Z [INFO] Loading Express server at /src/app.js
2023-10-05T14:30:55.125Z [INFO] Express version: 4.17.1
2023-10-05T14:30:55.126Z [INFO] NestJS version: 9.0.1
2023-10-05T14:30:55.127Z [INFO] Application listening on port 3000
```
```json
{"id": "g003034-4", "task": "gate", "options": ["yes", "no"], "answer": "yes", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "yes"}, "agree": 1.0, "kind": "test run output"}
```

**g001491-3** (gate, pull request description with a short diff) → `no`

```text
We updated the authentication service to use latest version 4.2.0 of the AuthLib package, which includes security fixes. Changes are in `src/AuthService/AuthenticationService.cs`. The configuration now points to `appsettings.json` for the new endpoint URLs. 

The service now enforces a timeout of 5 seconds for API requests, down from the previous 10 seconds. A test was added to verify this change in `src/AuthService.Tests/ServiceTests.cs`.

The version change resolves a compatibility issue with the new .NET Core 3.1 framework version in our CI pipeline. No issues were reported during the merge process.

Additionally, we fixed a bug in the `CreateUser` method where the `UserExists` check was returning false for existing users. The test coverage for this function has been improved to 90%.

Is the configuration pointing to `appsettings_old.json`?
```
```json
{"id": "g001491-3", "task": "gate", "options": ["yes", "no"], "answer": "no", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "no", "allenai/Olmo-3-7B-Instruct": "no", "ibm-granite/granite-4.0-micro": "no"}, "agree": 1.0, "kind": "pull request description with a short diff"}
```

**g003622-3** (gate, source code snippet) → `yes`

```text
const express = require('express');
const app = express();
const port = 3000;

app.use(express.json());
app.post('/upload', (req, res) => {
  try {
    const file = req.files.file;
    if (!file) throw new Error("No file provided");

    if (file.size > 1048576) throw new Error("File size too large");

    // Save file to disk
    file.mv(`./uploads/${file.originalname}`, err => {
      if (err) throw err;
      res.status(200).send("File uploaded successfully");
    });
  } catch (err) {
    res.status(400).send(err.message);
  }
});

const logger = require('./middleware/logger');
app.use(logger);

app.listen(port, () => {
  console.log(`Server running on port ${port}`);
});

Is the file saved to the local uploads directory?
```
```json
{"id": "g003622-3", "task": "gate", "options": ["yes", "no"], "answer": "yes", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "yes"}, "agree": 1.0, "kind": "source code snippet"}
```

**g005744-0** (gate, API request and response, or an API spec excerpt) → `yes`

```text
Is the current version of the service 1.2.3?

{
  "command": "update-service",
  "timestamp": "2023-10-05T14:30:00Z",
  "service": "webapp",
  "version": "1.2.3",
  "changes": [
    {
      "module": "api",
      "description": "Add new endpoint /v2/auth"
    },
    {
      "module": "database",
      "description": "Migrate to PostgreSQL version 13 and update schema"
    },
    {
      "module": "file-system",
      "description": "Update configuration files in /etc/webapp/config"
    }
  ],
  "next-version": "1.2.4",
  "status": "in-progress"
}
```
```json
{"id": "g005744-0", "task": "gate", "options": ["yes", "no"], "answer": "yes", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "yes"}, "agree": 1.0, "kind": "API request and response, or an API spec excerpt"}
```

**g000391-9** (gate, cron, systemd or scheduler configuration) → `Ambiguous Input`

```text
Is the time limit of 1 hour appropriate for all possible workloads?

#!/bin/bash
#SBATCH --job-name="daily-snapshot"
#SBATCH --output=/var/log/snapshot.out
#SBATCH --error=/var/log/snapshot.err
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --mem=4G

# Take a daily snapshot of the /data directory
DATE=$(date +%Y%m%d_%H%M%S)
tar -czf /backup/snapshot_${DATE}.tar.gz /data
echo "Snapshot completed at $DATE" >> /var/log/snapshot.log
```
```json
{"id": "g000391-9", "task": "gate", "options": ["yes", "no"], "answer": "Ambiguous Input", "ambiguous": true, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "no", "allenai/Olmo-3-7B-Instruct": "yes", "ibm-granite/granite-4.0-micro": "no"}, "agree": 0.6667, "kind": "cron, systemd or scheduler configuration", "reason": "contested: whether using a fixed time limit is better than a dynamic one depends on the workload and resource constraints"}
```

**g000619-9** (gate, Dockerfile or docker compose file) → `Ambiguous Input`

```text
FROM alpine:3.18
RUN apk add --no-cache git
WORKDIR /opt/license-checker
COPY . .
RUN ./license-checker.sh
CMD ["sh", "-c", "echo 'License compliance check complete at $(date +"%Y-%m-%d")'"]

Is using the alpine:3.18 image considered best practice for production environments?
```
```json
{"id": "g000619-9", "task": "gate", "options": ["yes", "no"], "answer": "Ambiguous Input", "ambiguous": true, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "yes", "allenai/Olmo-3-7B-Instruct": "no", "ibm-granite/granite-4.0-micro": "no"}, "agree": 0.6667, "kind": "Dockerfile or docker compose file", "reason": "contested: Whether using a minimal base image like alpine is considered best practice depends on the specific use case and security requirements"}
```

**c003196-0** (change-type, commit message and unified diff) → `bugfix`

```text
Fixed incorrect volume mounting in docker-compose

diff --git a/docker-compose.yml b/docker-compose.yml
index 9e2db41..f3a8c2e 100644
--- a/docker-compose.yml
+++ b/docker-compose.yml
@@ -4,7 +4,7 @@
 version: '3.8'

 services:
-  db:
+  database:
    image: postgres:13
    volumes:
      - pgdata:/var/lib/postgresql/data
```
```json
{"id": "c003196-0", "task": "change-type", "options": ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"], "answer": "bugfix", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "bugfix", "allenai/Olmo-3-7B-Instruct": "bugfix", "ibm-granite/granite-4.0-micro": "bugfix"}, "agree": 1.0, "kind": "commit message and unified diff"}
```

**c001936-0** (change-type, commit message and unified diff) → `bugfix`

```text
Fix incorrect user authentication redirect URL

diff --git a/app/controllers/sessions_controller.rb b/app/controllers/sessions_controller.rb
index 8f0b3d8..2f3e5b0 100644
--- a/app/controllers/sessions_controller.rb
+++ b/app/controllers/sessions_controller.rb
@@ -17,7 +17,7 @@ class SessionsController < ApplicationController
   def create
     user = User.find_by(email: params[:session][:email].downcase)
     if user && user.authenticate(params[:session][:password])
-      redirect_to user_path(user), notice: "Signed in successfully."
+      redirect_to account_path(user), notice: "Signed in successfully."
     else
       flash.now[:alert] = "Invalid email or password."
       render :new
```
```json
{"id": "c001936-0", "task": "change-type", "options": ["feature", "bugfix", "refactor", "docs", "test", "build", "chore", "perf", "security"], "answer": "bugfix", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "bugfix", "allenai/Olmo-3-7B-Instruct": "bugfix", "ibm-granite/granite-4.0-micro": "bugfix"}, "agree": 1.0, "kind": "commit message and unified diff"}
```

**r000243-0** (risk-level, infrastructure change (Terraform or Kubernetes) shown as a diff or plan) → `low`

```text
The following change introduces a new Kubernetes ConfigMap to store default retry configurations for system components, ensuring consistent retry behavior across services without affecting existing configurations.

- Create a new ConfigMap named `retry-configs` in the `default` namespace.
- Add a key-value pair `default-retry-requests: "3"` to define the number of retries for HTTP requests.
- Ensure the ConfigMap is mounted into relevant deployments via a volume mount in the pod spec.
- Update the `volumeMounts` section of the deployment YAML files for affected services (e.g., `api-gateway`, `data-ingester`).
- Ensure the ConfigMap is referenced in the `volumes` section of the deployment YAML.
- No changes to existing services or data storage are required.
- The change does not affect user-facing behavior or data integrity.
- All changes are isolated to the Kubernetes configuration and do not require redeployment of existing services.
```
```json
{"id": "r000243-0", "task": "risk-level", "options": ["low", "medium", "high"], "answer": "low", "ambiguous": false, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "low", "allenai/Olmo-3-7B-Instruct": "low", "ibm-granite/granite-4.0-micro": "low"}, "agree": 1.0, "kind": "infrastructure change (Terraform or Kubernetes) shown as a diff or plan"}
```

**r001553-0** (risk-level, configuration change shown as a diff) → `Ambiguous Input`

```text
diff --git a/AppCode/UI/NotificationManager.swift b/AppCode/UI/NotificationManager.swift
index 1234567..89abcdef 100644
--- a/AppCode/UI/NotificationManager.swift
+++ b/AppCode/UI/NotificationManager.swift
@@ -42,7 +42,7 @@ class NotificationManager {
         if let existingSettings = SettingsManager.shared.getPushNotificationsSettings() {
             let isEnabled = existingSettings.isEnabled
             let badgeCount = existingSettings.badgeCount
-            if isEnabled && badgeCount > 10 {
+            if isEnabled && badgeCount > 20 {
                 self.sendPushNotification(message)
             }
         }
```
```json
{"id": "r001553-0", "task": "risk-level", "options": ["low", "medium", "high"], "answer": "Ambiguous Input", "ambiguous": true, "teachers": {"Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": "medium", "allenai/Olmo-3-7B-Instruct": "high", "ibm-granite/granite-4.0-micro": "medium"}, "agree": 0.6667, "kind": "configuration change shown as a diff", "reason": "mixed: its risk depends on facts that are not shown (traffic, how widely the code is used, whether backups exist), so it could reasonably be judged high or medium"}
```

