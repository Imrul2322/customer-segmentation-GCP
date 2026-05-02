/**
 * Haversine distance formula — returns the great-circle distance (miles)
 * between two lat/lon coordinate pairs using the spherical law of cosines.
 *
 * Used in feature engineering to measure the proximity of a customer's
 * shipping address to each distribution center, enabling spatial logistics
 * features for downstream K-Means clustering.
 *
 * @param {string} lat1  Column reference or literal for origin latitude
 * @param {string} lon1  Column reference or literal for origin longitude
 * @param {string} lat2  Column reference or literal for destination latitude
 * @param {string} lon2  Column reference or literal for destination longitude
 * @returns {string}     BigQuery SQL expression that evaluates to FLOAT64 miles
 */
function haversineDistanceMiles(lat1, lon1, lat2, lon2) {
  return `
    (
      2 * 3958.8 * ASIN(
        SQRT(
          POW(SIN((RADIANS(${lat2}) - RADIANS(${lat1})) / 2.0), 2)
          + COS(RADIANS(${lat1}))
            * COS(RADIANS(${lat2}))
            * POW(SIN((RADIANS(${lon2}) - RADIANS(${lon1})) / 2.0), 2)
        )
      )
    )
  `.trim();
}

/**
 * Returns a CASE expression that buckets a continuous distance (miles)
 * into ordinal proximity tiers used as an interpretable categorical feature.
 *
 * @param {string} distanceExpr  SQL expression returning numeric miles
 * @returns {string}             BigQuery CASE SQL expression
 */
function distanceTier(distanceExpr) {
  return `
    CASE
      WHEN ${distanceExpr} < 100   THEN 'local'
      WHEN ${distanceExpr} < 500   THEN 'regional'
      WHEN ${distanceExpr} < 1500  THEN 'national'
      ELSE                              'cross_country'
    END
  `.trim();
}

module.exports = { haversineDistanceMiles, distanceTier };
