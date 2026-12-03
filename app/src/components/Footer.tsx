/**
 * Provenance footer — the brief's "state where you got the dataset" made
 * inescapable: it appears at the bottom of the page on every load.
 */
export default function Footer() {
  return (
    <footer className="footer">
      <div className="footer__inner">
        <div>
          <h3>About</h3>
          <p>
            CAI 5735 final project — an interactive study of how well five classification
            models predict <strong>diabetes or prediabetes</strong> from self-reported CDC
            health indicators, and a playground for trying them on new respondents.
          </p>
          <p>
            Team: <strong>Karissa Kocourek</strong> &amp; <strong>Cameron Wilson</strong>
          </p>
          <p>
            Notebook &amp; app drafted with AI assistance (Bionic with local Qwen3.8 27B,
            Nov 29 – Dec 3, 2026); every result verified locally and all final wording the authors'.
          </p>
        </div>
        <div>
          <h3>Data</h3>
          <p>
            CDC Diabetes Health Indicators
            <br />
            UCI Machine Learning Repository{' '}
            <a href="https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators" target="_blank" rel="noreferrer">
              dataset #891
            </a>
          </p>
          <p>
            <a href="https://doi.org/10.24432/C53919" target="_blank" rel="noreferrer">
              doi:10.24432/C53919
            </a>
            {' '}· CC-BY 4.0
          </p>
          <p>Source survey: CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015.</p>
        </div>
        <div>
          <h3>Code</h3>
          <p>
            <a href="https://github.com/cgwilson29/CAI5735_Final_Project" target="_blank" rel="noreferrer">
              cgwilson29/CAI5735_Final_Project
            </a>
          </p>
          <p>marimo notebook · scikit-learn · React + Vite</p>
          <p>Built as a static site — all inference runs in your browser.</p>
        </div>
      </div>
      <div className="footer__bottom">
        <span>© 2026 Karissa Kocourek &amp; Cameron Wilson</span>
        <span>Screening-triage study — never a diagnosis.</span>
      </div>
    </footer>
  )
}
