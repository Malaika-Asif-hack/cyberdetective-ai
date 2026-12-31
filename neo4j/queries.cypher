// =====================================================================
// CyberDetective AI — parameterised reasoning queries
// In Neo4j Browser set parameters first, e.g.
//   :param case_id => 'CASE-04'
//   :param account_id => 'RES-FAC-112'
// The same queries are executed from Python in src/knowledge_graph.py (Neo4jStore).
// =====================================================================

// Q1. All evidence belonging to a case
MATCH (e:Evidence)-[:BELONGS_TO]->(c:Case:CyberDetectiveV2 {case_id:$case_id})
RETURN e.original_id AS evidence, e.event_type AS type, e.reliability AS reliability
ORDER BY evidence;

// Q2. Connected accounts and the devices they used
MATCH (a:Account)-[:BELONGS_TO]->(:Case:CyberDetectiveV2 {case_id:$case_id}), (a)-[:USES_DEVICE]->(d:Device)
RETURN a.original_id AS account, collect(DISTINCT d.original_id) AS devices;

// Q3. Multi-hop traversal: evidence reachable from an account within 3 hops
MATCH p=(a:Account:CyberDetectiveV2 {case_id:$case_id, original_id:$account_id})-[*1..3]-(e:Evidence)
WHERE all(n IN nodes(p) WHERE n.case_id=$case_id AND NOT n:Case)
RETURN DISTINCT e.original_id AS evidence, length(p) AS hops
ORDER BY hops;

// Q4. Evidence supporting / contradicting each hypothesis
MATCH (h:Hypothesis)-[:BELONGS_TO]->(:Case:CyberDetectiveV2 {case_id:$case_id})
OPTIONAL MATCH (s:Evidence)-[:SUPPORTS]->(h)
OPTIONAL MATCH (x:Evidence)-[:CONTRADICTS]->(h)
RETURN h.name AS hypothesis, h.status AS status,
       collect(DISTINCT s.original_id) AS supporting, collect(DISTINCT x.original_id) AS contradicting;

// Q5. Explicit reasoning rule (graph pattern):
//     an account that accessed a file WITHOUT authorisation AND generated an
//     outbound transfer is a candidate data-leakage pattern (hypothesis only).
MATCH (a:Account)-[:BELONGS_TO]->(:Case:CyberDetectiveV2 {case_id:$case_id})
MATCH (a)-[:ACCESSED_FILE {permission:'unauthorized'}]->(f:File)
MATCH (a)-[:GENERATED_EVENT]->(t:Event {event_type:'DATA_TRANSFER_OUT'})
RETURN a.original_id AS account, collect(DISTINCT f.original_id) AS files, count(DISTINCT t) AS transfers;

// Q6. Reasoning rule: devices with an AV alert AND a beacon (malware indicators)
MATCH (d:Device)<-[:OBSERVED_ON]-(e1:Event {event_type:'AV_ALERT'})
MATCH (d)<-[:OBSERVED_ON]-(e2:Event {event_type:'NETWORK_BEACON'})
WHERE (d)-[:BELONGS_TO]->(:Case:CyberDetectiveV2 {case_id:$case_id})
RETURN d.original_id AS device, count(DISTINCT e1) AS alerts, count(DISTINCT e2) AS beacons;

// Q7. Chronological chain of recorded ordering facts
MATCH p=(a:Event)-[:PRECEDES*1..5]->(b:Event)
WHERE (a)<-[:RELATED_TO]-(:Evidence)-[:BELONGS_TO]->(:Case:CyberDetectiveV2 {case_id:$case_id})
RETURN [n IN nodes(p) | n.original_id] AS ordered_events ORDER BY length(p) DESC LIMIT 5;

// Q8. Shortest connection between two entities (explains HOW they are related)
MATCH p=shortestPath((x:CyberDetectiveV2 {case_id:$case_id, original_id:$from_id})-[*..6]-(y:CyberDetectiveV2 {case_id:$case_id, original_id:$to_id}))
WHERE all(n IN nodes(p) WHERE n.case_id=$case_id)
RETURN [n IN nodes(p) | n.original_id] AS path, [r IN relationships(p) | type(r)] AS relationships;

// Q9. Tasks required for the case and their dependencies
MATCH (c:Case:CyberDetectiveV2 {case_id:$case_id})-[:REQUIRES]->(t:InvestigationTask)
OPTIONAL MATCH (t)-[:REQUIRES]->(d:InvestigationTask)
RETURN t.original_id AS task, t.name AS name, collect(d.original_id) AS depends_on;

// Q10. Recommended defensive actions per hypothesis
MATCH (h:Hypothesis)-[:BELONGS_TO]->(:Case:CyberDetectiveV2 {case_id:$case_id})
OPTIONAL MATCH (h)-[:RECOMMENDS]->(a:DefensiveAction)
RETURN h.name AS hypothesis, collect(a.name) AS actions;

// Cleanup (optional): remove one case's graph
// MATCH (n:CyberDetectiveV2 {case_id:$case_id}) DETACH DELETE n;
