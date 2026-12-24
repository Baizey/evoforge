use super::{Parameters, Space, donor};
use crate::{Parents, Rng, RngExt};

/// How the family contribution is computed when blend is nonzero. Each
/// selected parent slot counts once, independently of any extra donor bias.
#[derive(Clone, Copy, Debug)]
pub enum Aggregate {
    Mean,
    Median,
    /// Geometric for nonnegative parameters (zero absorbs), arithmetic for
    /// signed fitness preferences, where a geometric mean is not defined.
    Geometric,
}

impl Parameters {
    pub(super) fn check_bounds(&self, min: &Self, max: &Self) {
        macro_rules! check {
            ($($field:ident),*) => { $(assert!((min.$field..=max.$field).contains(&self.$field), concat!("invalid bounds or value for ", stringify!($field)));)* };
        }
        fields!(check);
    }
    pub(super) fn validate(&self) {
        assert!(self.parents > 0 && self.parameter_parents > 0 && self.tournament > 0);
        assert!(self.strength.is_finite() && self.strength >= 0.0);
        for p in [
            self.switch,
            self.tail,
            self.independent,
            self.blend,
            self.parameter_rate,
            self.parameter_step,
        ] {
            assert!((0.0..=1.0).contains(&p), "expected probability in [0, 1]");
        }
        for bias in [self.parameter_bias, self.donor_bias] {
            assert!((-1.0..=1.0).contains(&bias), "expected bias in [-1, 1]");
        }
    }
}

impl Space {
    /// Use the lead parent's current transmission settings for all loci,
    /// including the child's own transmission settings. Real perturbations
    /// are uniform within ±step times the allowed range, then clamped. Integer
    /// perturbations have a minimum nonzero radius of one, then round.
    pub fn inherit<G>(
        &self,
        aggregate: Aggregate,
    ) -> impl FnMut(&Parents<G, Parameters>, &Parameters, &mut Parameters, &mut Rng) + use<G> {
        self.transmit(aggregate, true, self.max)
    }

    /// Coupled-count control: transmit just the solution count, then copy it
    /// to the meta count. Supply equal count bounds and equal founder counts.
    /// No donor or mutation draws are spent on the redundant locus.
    pub fn shared<G>(
        &self,
        aggregate: Aggregate,
    ) -> impl FnMut(&Parents<G, Parameters>, &Parameters, &mut Parameters, &mut Rng) + use<G> {
        assert_eq!(self.min.parents, self.min.parameter_parents);
        assert_eq!(self.max.parents, self.max.parameter_parents);
        let max = Parameters {
            parameter_parents: self.min.parameter_parents,
            ..self.max
        };
        let mut inherit = self.transmit(aggregate, true, max);
        move |parents, plan, child, rng| {
            assert_eq!(
                parents[0].controls().parents,
                parents[0].controls().parameter_parents
            );
            inherit(parents, plan, child, rng);
            child.parameter_parents = child.parents;
        }
    }

    /// Experimental control: perturb the original plan at each birth without
    /// copying the resulting settings into descendants. A surviving child
    /// can still express its mating controls when selected as a lead.
    pub fn resample<G>(
        &self,
    ) -> impl FnMut(&Parents<G, Parameters>, &Parameters, &mut Parameters, &mut Rng) + use<G> {
        self.transmit(Aggregate::Mean, false, self.max)
    }

    fn transmit<G>(
        &self,
        aggregate: Aggregate,
        inherited: bool,
        max: Parameters,
    ) -> impl FnMut(&Parents<G, Parameters>, &Parameters, &mut Parameters, &mut Rng) + use<G> {
        let min = self.min;
        let mut scratch = Vec::new();
        move |parents, plan, child, rng| {
            let rules = if inherited {
                parents[0].controls()
            } else {
                plan
            };
            // A single meta parent needs neither donor draws nor blending.
            // Full blending discards the individual donor entirely.
            let shared = (inherited && parents.count() > 1).then(|| {
                if rules.blend == 1.0 {
                    0
                } else {
                    donor(parents, rules.parameter_bias, None, rng)
                }
            });
            let mut birth = Birth {
                parents,
                rules,
                shared,
                aggregate,
                scratch: &mut scratch,
                rng,
            };
            macro_rules! signed {
                (donor_bias) => {
                    true
                };
                (parameter_bias) => {
                    true
                };
                ($other:ident) => {
                    false
                };
            }
            macro_rules! transmit {
                ($($field:ident),*) => {
                    Parameters {
                        $($field: birth.locus(min.$field, max.$field, |p| p.$field, signed!($field)),)*
                    }
                };
            }
            *child = fields!(transmit);
        }
    }
}

trait Value: Copy + PartialEq {
    fn number(self) -> f64;
    fn from_number(x: f64) -> Self;
    fn radius(step: f64) -> f64;
}
impl Value for f64 {
    fn number(self) -> f64 {
        self
    }
    fn from_number(x: f64) -> Self {
        x
    }
    fn radius(step: f64) -> f64 {
        step
    }
}
impl Value for usize {
    fn number(self) -> f64 {
        self as f64
    }
    fn from_number(x: f64) -> Self {
        x.round() as usize
    }
    fn radius(step: f64) -> f64 {
        step.max(1.0)
    }
}

struct Birth<'a, G> {
    parents: &'a Parents<'a, G, Parameters>,
    rules: &'a Parameters,
    shared: Option<usize>,
    aggregate: Aggregate,
    scratch: &'a mut Vec<f64>,
    rng: &'a mut Rng,
}

impl<G> Birth<'_, G> {
    fn locus<T: Value>(
        &mut self,
        min: T,
        max: T,
        get: impl Fn(&Parameters) -> T,
        signed: bool,
    ) -> T {
        if min == max {
            return min;
        }
        let rules = self.rules;
        let mut value = if let Some(shared) = self.shared {
            let index = if rules.blend < 1.0
                && rules.independent > 0.0
                && self.rng.random_bool(rules.independent)
            {
                donor(self.parents, rules.parameter_bias, None, self.rng)
            } else {
                shared
            };
            get(self.parents[index].controls()).number()
        } else {
            get(rules).number()
        };
        let (lo, hi) = (min.number(), max.number());
        if self.shared.is_some() && rules.blend > 0.0 {
            let values = self.parents.iter().map(|p| get(p.controls()).number());
            let n = values.len();
            let family = match self.aggregate {
                Aggregate::Median => {
                    self.scratch.clear();
                    self.scratch.extend(values);
                    self.scratch.sort_unstable_by(f64::total_cmp);
                    self.scratch[(n - 1) / 2].midpoint(self.scratch[n / 2])
                }
                Aggregate::Geometric if !signed => {
                    (values.map(f64::ln).sum::<f64>() / n as f64).exp()
                }
                _ => values.sum::<f64>() / n as f64,
            };
            value = (1.0 - rules.blend) * value + rules.blend * family;
        }
        if rules.parameter_step > 0.0
            && rules.parameter_rate > 0.0
            && self.rng.random_bool(rules.parameter_rate)
        {
            let radius = T::radius((hi - lo) * rules.parameter_step);
            value += (2.0 * self.rng.random::<f64>() - 1.0) * radius;
        }
        T::from_number(value.clamp(lo, hi))
    }
}
