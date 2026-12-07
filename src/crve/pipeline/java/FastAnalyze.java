import java.io.StringReader;

import org.terrier.indexing.tokenisation.TokenStream;
import org.terrier.indexing.tokenisation.Tokeniser;
import org.terrier.terms.PorterStemmer;
import org.terrier.terms.Stopwords;

/**
 * The steps of TerrierQueryAnalyzer.analyze (tokenise, lower-case, drop stopwords, Porter stem) run inside the JVM, so the
 * caller crosses the Java boundary once per text instead of several times per token. Returns the terms joined by '\n'.
 */
public class FastAnalyze {
    private final Tokeniser tokeniser = Tokeniser.getTokeniser();
    private final Stopwords stopwords = new Stopwords(null);
    private final PorterStemmer stemmer = new PorterStemmer(null);

    public String analyze(String text) {
        StringBuilder out = new StringBuilder(text.length());
        try {
            TokenStream stream = tokeniser.tokenise(new StringReader(text));
            while (stream.hasNext()) {
                String token = stream.next();
                if (token == null || token.isEmpty()) {
                    continue;
                }
                String lower = token.toLowerCase(java.util.Locale.ROOT);
                if (stopwords.isStopword(lower)) {
                    continue;
                }
                String term = stemmer.stem(lower);
                if (term != null && !term.isEmpty()) {
                    out.append(term).append('\n');
                }
            }
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
        return out.toString();
    }
}
