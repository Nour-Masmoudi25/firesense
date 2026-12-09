-- Questions posées aux données en SQL. Mêmes requêtes sur Athena (AWS) et sur SQLite (tests locaux).
-- Les chiffres sont comparés à un calcul indépendant en pandas par tests/test_athena.py.

-- name: niveaux_test
-- Taux de feux observés le lendemain, par niveau de risque, sur le jeu de TEST (2024-2025).
SELECT level AS niveau, COUNT(*) AS zones_jours, SUM(label_d1) AS feux,
       ROUND(100.0 * SUM(label_d1) / COUNT(*), 2) AS taux_pct
FROM firesense.predictions
WHERE split = 'test'
GROUP BY level
ORDER BY taux_pct;

-- name: concentration_test
-- Les niveaux élevé + très élevé : quelle part des zones-jours, quelle part des feux ?
SELECT ROUND(100.0 * SUM(CASE WHEN level IN ('élevé', 'très élevé') THEN 1 ELSE 0 END) / COUNT(*), 1) AS part_zones_jours_pct,
       ROUND(100.0 * SUM(CASE WHEN level IN ('élevé', 'très élevé') THEN label_d1 ELSE 0 END) / SUM(label_d1), 1) AS part_des_feux_pct
FROM firesense.predictions
WHERE split = 'test';

-- name: precision_top10_par_jour
-- Chaque jour, on garde les 10 zones les mieux classées : quel taux contient un feu le lendemain ?
SELECT COUNT(*) AS zones_jours, SUM(label_d1) AS feux_dans_le_top10,
       ROUND(100.0 * SUM(label_d1) / COUNT(*), 2) AS taux_top10_pct
FROM (SELECT label_d1, ROW_NUMBER() OVER (PARTITION BY "date" ORDER BY risk DESC) AS rang
      FROM firesense.predictions
      WHERE split = 'test')
WHERE rang <= 10;

-- name: calibration_par_decile
-- On classe les zones-jours du test en 10 groupes de risque croissant : le risque prédit moyen
-- est-il proche du taux de feux observé ?
SELECT decile, COUNT(*) AS n, ROUND(100.0 * AVG(risk), 2) AS risque_moyen_pct,
       ROUND(100.0 * AVG(CAST(label_d1 AS DOUBLE)), 2) AS taux_observe_pct
FROM (SELECT risk, label_d1, NTILE(10) OVER (ORDER BY risk) AS decile
      FROM firesense.predictions
      WHERE split = 'test')
GROUP BY decile
ORDER BY decile;

-- name: saisonnalite
-- Taux de zones-jours avec feu le lendemain, par mois (toutes années 2015-2025).
SELECT substr("date", 6, 2) AS mois, COUNT(*) AS zones_jours, SUM(label_d1) AS feux,
       ROUND(100.0 * SUM(label_d1) / COUNT(*), 2) AS taux_pct
FROM firesense.dataset
GROUP BY substr("date", 6, 2)
ORDER BY mois;

-- name: zones_les_plus_touchees
-- Les 10 zones qui ont le plus souvent un feu le lendemain (toutes années).
SELECT zone_id, SUM(label_d1) AS jours_avec_feu, ROUND(100.0 * SUM(label_d1) / COUNT(*), 1) AS taux_pct
FROM firesense.dataset
GROUP BY zone_id
ORDER BY jours_avec_feu DESC, zone_id
LIMIT 10;
