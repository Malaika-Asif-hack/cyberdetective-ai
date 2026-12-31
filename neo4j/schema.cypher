// =====================================================================
// CyberDetective AI — Neo4j graph schema (Neo4j 5.x / AuraDB Free)
// Run in Neo4j Browser, or let Python run it: Neo4jStore.create_schema()
// All data are FICTIONAL. No credentials are stored in this file.
// =====================================================================

// ---- uniqueness constraints (one per node label) ---------------------
CREATE CONSTRAINT case_id              IF NOT EXISTS FOR (n:Case)              REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT account_id           IF NOT EXISTS FOR (n:Account)           REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT device_id            IF NOT EXISTS FOR (n:Device)            REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT loginsession_id      IF NOT EXISTS FOR (n:LoginSession)      REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT file_id              IF NOT EXISTS FOR (n:File)              REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT event_id             IF NOT EXISTS FOR (n:Event)             REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT evidence_id          IF NOT EXISTS FOR (n:Evidence)          REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT incidentcategory_id  IF NOT EXISTS FOR (n:IncidentCategory)  REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT hypothesis_id        IF NOT EXISTS FOR (n:Hypothesis)        REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT investigationtask_id IF NOT EXISTS FOR (n:InvestigationTask) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT defensiveaction_id   IF NOT EXISTS FOR (n:DefensiveAction)   REQUIRE n.id IS UNIQUE;

// ---- node properties (documentation) ---------------------------------
// (:Case              {id})
// (:Account           {id, role, department, mfa})
// (:Device            {id, device_type, location})
// (:LoginSession      {id, start, end})
// (:File              {id, sensitivity})
// (:Event             {id, event_type, time})
// (:Evidence          {id, source, reliability, event_type, time, missing, description})
// (:IncidentCategory  {id, name})                 -- ML prediction, linked with source='ML prediction'
// (:Hypothesis        {id, name, status, score})  -- rule-engine output (uncalibrated score)
// (:InvestigationTask {id, name, skill, effort})
// (:DefensiveAction   {id, name})

// ---- relationship types ----------------------------------------------
// (Account|Device|Evidence|LoginSession|Hypothesis)-[:BELONGS_TO]->(Case)
// (Account)-[:USES_DEVICE]->(Device)
// (Account)-[:INITIATED_SESSION]->(LoginSession)
// (Event|Account)-[:ACCESSED_FILE {permission}]->(File)
// (Account|LoginSession)-[:GENERATED_EVENT]->(Event)
// (Event|LoginSession)-[:OBSERVED_ON]->(Device)
// (Evidence)-[:RELATED_TO]->(Event) ; (Case)-[:RELATED_TO {source}]->(IncidentCategory)
// (Event)-[:PRECEDES {reason}]->(Event)
// (Evidence)-[:SUPPORTS]->(Hypothesis) ; (Evidence)-[:CONTRADICTS]->(Hypothesis)
// (Case)-[:REQUIRES]->(InvestigationTask) ; (InvestigationTask)-[:REQUIRES]->(InvestigationTask)
// (Hypothesis|Case)-[:RECOMMENDS]->(DefensiveAction)

// ---- example: create a minimal fragment with PARAMETERS ----------------
// :param case_id => 'CASE-04'
// MERGE (c:Case {id:$case_id});
// MERGE (a:Account {id:'RES-FAC-112'}) SET a.role='faculty' MERGE (a)-[:BELONGS_TO]->(c);
