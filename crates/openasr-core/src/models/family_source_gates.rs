//! Narrow source-shape CI gates for model-family trust boundaries.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{
    Attribute, Expr, ExprCall, ExprMethodCall, ExprStruct, Fields, GenericArgument, ImplItemFn,
    Item, ItemFn, ItemImpl, ItemMod, ItemUse, Member, Meta, PathArguments, ReturnType, Token, Type,
    Visibility,
};

fn models_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/models")
}

fn parse_source(path: &Path) -> syn::File {
    let source = std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read production source {}: {error}", path.display()));
    syn::parse_file(&source)
        .unwrap_or_else(|error| panic!("parse production source {}: {error}", path.display()))
}

fn assert_production_does_not_reference(path: &Path, symbol: &str) {
    let syntax = ProductionSyntax::collect(path);
    assert!(
        !syntax
            .identifiers
            .iter()
            .any(|identifier| identifier == symbol || identifier.ends_with(symbol)),
        "production source {} must derive family behavior from the architecture inventory, not reference {symbol}",
        path.display()
    );
}

fn assert_tuple_alias_components(path: &Path, alias: &str, expected: &[&str]) {
    let file = parse_source(path);
    let item = file
        .items
        .iter()
        .find_map(|item| match item {
            Item::Type(item) if item.ident == alias => Some(item),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{} must declare type alias {alias}", path.display()));
    let Type::Tuple(tuple) = item.ty.as_ref() else {
        panic!("{}::{alias} must be a tuple alias", path.display());
    };
    let actual = tuple
        .elems
        .iter()
        .map(|component| match component {
            Type::Path(path) => path
                .path
                .segments
                .last()
                .map(|segment| segment.ident.to_string())
                .unwrap_or_else(|| "<empty-path>".to_string()),
            _ => panic!(
                "{}::{alias} contains a non-path key component",
                path.display()
            ),
        })
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        expected,
        "{}::{alias} must contain immutable resident-runtime identity only; request capacity belongs to session state",
        path.display()
    );
}

#[derive(Default)]
pub(super) struct ProductionSyntax {
    identifiers: BTreeSet<String>,
    calls: BTreeSet<String>,
    methods: BTreeSet<String>,
    unsafe_impl_traits: BTreeSet<String>,
    seq2seq_step_evidence: Vec<bool>,
    provider_name_parses: BTreeSet<String>,
    architecture_literals: BTreeSet<String>,
    descriptor_updates: BTreeSet<String>,
    block_stack_none: bool,
    creates_request_output_pack: bool,
    borrowed_field_calls: BTreeSet<(String, String, String)>,
}

impl ProductionSyntax {
    pub(super) fn collect(path: &Path) -> Self {
        let file = parse_source(path);
        let mut syntax = Self::default();
        syntax.visit_file(&file);
        syntax
    }

    pub(super) fn references_identifier(&self, identifier: &str) -> bool {
        self.identifiers.contains(identifier)
    }

    pub(super) fn calls_or_invokes_method(&self, function: &str) -> bool {
        self.calls.contains(function) || self.methods.contains(function)
    }

    pub(super) fn has_unsafe_impl_for(&self, trait_name: &str) -> bool {
        self.unsafe_impl_traits.contains(trait_name)
    }

    fn calls_with_borrowed_field(&self, function: &str, receiver: &str, field: &str) -> bool {
        self.borrowed_field_calls.contains(&(
            function.to_string(),
            receiver.to_string(),
            field.to_string(),
        ))
    }

    fn file_architecture_overrides(&self) -> BTreeSet<&str> {
        // The forced aligner is an auxiliary pack, not a file ASR family.
        self.identifiers
            .iter()
            .filter(|name| {
                name.ends_with("_GGML_ARCHITECTURE_ID")
                    && name.as_str() != "QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID"
            })
            .chain(&self.architecture_literals)
            .map(String::as_str)
            .collect()
    }

    fn parses_provider_names(&self) -> bool {
        !self.provider_name_parses.is_empty()
    }
}

impl<'ast> Visit<'ast> for ProductionSyntax {
    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_const(self, node);
        }
    }

    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_static(self, node);
        }
    }

    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_mod(self, node);
        }
    }

    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        if !is_test_only(&node.attrs) {
            visit::visit_item_fn(self, node);
        }
    }

    fn visit_item_impl(&mut self, node: &'ast ItemImpl) {
        if !is_test_only(&node.attrs) {
            if node.unsafety.is_some()
                && let Some((trait_path, _)) = &node.trait_
                && let Some(trait_name) = trait_path.segments.last()
            {
                self.unsafe_impl_traits.insert(trait_name.ident.to_string());
            }
            if let Some((path, _)) = &node.trait_
                && path
                    .segments
                    .last()
                    .is_some_and(|part| part.ident == "Seq2SeqGreedyDecodeStepExecutor")
            {
                self.seq2seq_step_evidence.push(node.items.iter().any(|item| {
                    matches!(item, syn::ImplItem::Fn(method)
                        if method.sig.ident == "take_compute_evidence" && !is_test_only(&method.attrs))
                }));
            }
            visit::visit_item_impl(self, node);
        }
    }

    fn visit_item_use(&mut self, _node: &'ast ItemUse) {
        // Imports alone do not prove that production code uses a contract or
        // primitive. Any real type, value, or call site is visited separately.
    }

    fn visit_impl_item_fn(&mut self, node: &'ast ImplItemFn) {
        if !is_test_only(&node.attrs) {
            visit::visit_impl_item_fn(self, node);
        }
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        self.identifiers.extend(
            path.segments
                .iter()
                .map(|segment| segment.ident.to_string()),
        );
        visit::visit_path(self, path);
    }

    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if let Expr::Path(function) = node.func.as_ref()
            && let Some(last) = function.path.segments.last()
        {
            self.calls.insert(last.ident.to_string());
            for argument in &node.args {
                let Expr::Reference(reference) = argument else {
                    continue;
                };
                let Expr::Field(field) = reference.expr.as_ref() else {
                    continue;
                };
                let Expr::Path(receiver) = field.base.as_ref() else {
                    continue;
                };
                let Some(receiver) = receiver.path.get_ident() else {
                    continue;
                };
                let Member::Named(field) = &field.member else {
                    continue;
                };
                self.borrowed_field_calls.insert((
                    last.ident.to_string(),
                    receiver.to_string(),
                    field.to_string(),
                ));
            }
            if last.ident == "create"
                && function
                    .path
                    .segments
                    .iter()
                    .any(|segment| segment.ident == "File")
                && node.args.iter().any(expr_is_request_output_pack)
            {
                self.creates_request_output_pack = true;
            }
        }
        visit::visit_expr_call(self, node);
    }

    fn visit_expr_match(&mut self, node: &'ast syn::ExprMatch) {
        if policy_subject(&node.expr).as_deref() == Some("model_architecture") {
            for arm in &node.arms {
                let mut record = |pat: &syn::Pat| {
                    if let syn::Pat::Lit(value) = pat
                        && let syn::Lit::Str(value) = &value.lit
                    {
                        self.architecture_literals.insert(value.value());
                    }
                };
                match &arm.pat {
                    syn::Pat::Or(or) => or.cases.iter().for_each(record),
                    pat => record(pat),
                }
            }
        }
        visit::visit_expr_match(self, node);
    }

    fn visit_expr_binary(&mut self, node: &'ast syn::ExprBinary) {
        if matches!(node.op, syn::BinOp::Eq(_) | syn::BinOp::Ne(_)) {
            for (subject, literal) in [(&node.left, &node.right), (&node.right, &node.left)] {
                let Expr::Lit(value) = literal.as_ref() else {
                    continue;
                };
                let syn::Lit::Str(value) = &value.lit else {
                    continue;
                };
                match policy_subject(subject).as_deref() {
                    Some("model_architecture") => {
                        self.architecture_literals.insert(value.value());
                    }
                    Some("provider_name" | "backend_name") if is_provider_label(&value.value()) => {
                        self.provider_name_parses.insert(value.value());
                    }
                    _ => {}
                }
            }
        }
        visit::visit_expr_binary(self, node);
    }

    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        self.methods.insert(node.method.to_string());
        if matches!(
            node.method.to_string().as_str(),
            "contains" | "starts_with" | "ends_with" | "eq_ignore_ascii_case"
        ) {
            for argument in &node.args {
                if let Expr::Lit(literal) = argument
                    && let syn::Lit::Str(value) = &literal.lit
                    && is_provider_label(&value.value())
                {
                    self.provider_name_parses.insert(value.value());
                }
            }
        }
        visit::visit_expr_method_call(self, node);
    }

    fn visit_expr_struct(&mut self, node: &'ast ExprStruct) {
        if node.rest.is_some()
            && let Some(part) = node.path.segments.last()
            && matches!(
                part.ident.to_string().as_str(),
                "OpenAsrArchitectureDescriptor" | "OpenAsrExecutionContract"
            )
        {
            self.descriptor_updates.insert(part.ident.to_string());
        }
        self.block_stack_none |= node.fields.iter().any(|field| {
            matches!(&field.member, Member::Named(name) if name == "block_stack")
                && matches!(&field.expr, Expr::Path(path) if path.path.is_ident("None"))
        });
        visit::visit_expr_struct(self, node);
    }
}

fn policy_subject(expr: &Expr) -> Option<String> {
    let name = match expr {
        Expr::Path(path) => path.path.get_ident()?,
        Expr::Field(field) => match &field.member {
            Member::Named(name) => name,
            Member::Unnamed(_) => return None,
        },
        Expr::MethodCall(call) => &call.method,
        _ => return None,
    };
    Some(name.to_string())
}

fn is_provider_label(label: &str) -> bool {
    matches!(
        label.to_ascii_lowercase().as_str(),
        "cpu" | "gpu" | "metal" | "hip" | "rocm" | "cuda" | "nvidia" | "vulkan"
    )
}

fn expr_is_request_output_pack(expr: &Expr) -> bool {
    match expr {
        Expr::Reference(reference) => expr_is_request_output_pack(&reference.expr),
        Expr::Field(field) => {
            matches!(&field.member, Member::Named(name) if name == "output_pack")
                && matches!(field.base.as_ref(), Expr::Path(path) if path.path.is_ident("request"))
        }
        _ => false,
    }
}

fn is_test_only(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attribute| {
        if attribute.path().is_ident("test") {
            return true;
        }
        if !attribute.path().is_ident("cfg") {
            return false;
        }
        let Meta::List(list) = &attribute.meta else {
            return false;
        };
        list.parse_args::<Meta>()
            .is_ok_and(|predicate| cfg_predicate_is_test_only(&predicate))
    })
}

fn cfg_predicate_is_test_only(predicate: &Meta) -> bool {
    match predicate {
        Meta::Path(path) => path.is_ident("test"),
        Meta::NameValue(value) => {
            value.path.is_ident("feature")
                && matches!(
                    &value.value,
                    Expr::Lit(literal)
                        if matches!(&literal.lit, syn::Lit::Str(feature) if feature.value() == "testing")
                )
        }
        Meta::List(list) if list.path.is_ident("all") || list.path.is_ident("any") => {
            let Ok(children) =
                list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
            else {
                return false;
            };
            if list.path.is_ident("all") {
                children.iter().any(cfg_predicate_is_test_only)
            } else {
                !children.is_empty() && children.iter().all(cfg_predicate_is_test_only)
            }
        }
        Meta::List(_) => false,
    }
}

fn rust_files_below(root: &Path, output: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(root).expect("read model source directory") {
        let path = entry.expect("read model source entry").path();
        if path.is_dir() {
            rust_files_below(&path, output);
        } else if path.extension().and_then(|value| value.to_str()) == Some("rs") {
            output.push(path);
        }
    }
}

// Follow module declarations rather than guessing which files are test fixtures by name.
struct FamilyImports {
    directory: PathBuf,
    path_attr_directory: PathBuf,
    depth: usize,
    inside_models: bool,
    model_roots: BTreeSet<String>,
    paths: Vec<Vec<String>>,
    targets: BTreeSet<String>,
}

impl FamilyImports {
    fn new(directory: PathBuf, depth: usize, inside_models: bool) -> Self {
        Self {
            path_attr_directory: directory.clone(),
            directory,
            depth,
            inside_models,
            model_roots: BTreeSet::new(),
            paths: Vec::new(),
            targets: BTreeSet::new(),
        }
    }

    fn finish(mut self) -> BTreeSet<String> {
        // Module imports are visible even above their declaration.
        for path in std::mem::take(&mut self.paths) {
            self.record(&path, None);
        }
        self.targets
    }

    fn record(&mut self, path: &[String], alias: Option<String>) {
        let path = match path {
            [head, tail @ ..] if head == "self" => tail,
            _ => path,
        };
        let parents = path.iter().take_while(|part| *part == "super").count();
        let tail = if self.inside_models && parents > 0 && parents + 1 == self.depth {
            &path[parents..]
        } else if matches!(path, [root, models, ..] if root == "crate" && models == "models") {
            &path[2..]
        } else if parents > 0
            && parents == self.depth
            && path.get(parents).is_some_and(|s| s == "models")
        {
            &path[parents + 1..]
        } else if path
            .first()
            .is_some_and(|root| self.model_roots.contains(root))
        {
            &path[1..]
        } else {
            return;
        };
        if let Some(target) = tail.first().filter(|name| *name != "self") {
            self.targets.insert(target.clone());
        } else if let Some(alias) = alias {
            self.model_roots.insert(alias);
        }
    }

    fn import(&mut self, prefix: &mut Vec<String>, tree: &syn::UseTree) {
        use syn::UseTree;
        match tree {
            UseTree::Path(path) => {
                prefix.push(path.ident.to_string());
                self.import(prefix, &path.tree);
                prefix.pop();
            }
            UseTree::Group(group) => {
                for item in &group.items {
                    self.import(prefix, item);
                }
            }
            UseTree::Name(_) | UseTree::Rename(_) | UseTree::Glob(_) => {
                let (name, alias) = match tree {
                    UseTree::Name(item) => {
                        let name = item.ident.to_string();
                        let alias = if name == "self" {
                            prefix.last().cloned()
                        } else {
                            Some(name.clone())
                        };
                        (name, alias)
                    }
                    UseTree::Rename(item) => {
                        (item.ident.to_string(), Some(item.rename.to_string()))
                    }
                    _ => ("*".into(), None),
                };
                prefix.push(name);
                if alias.is_some() {
                    self.record(prefix, alias);
                }
                self.paths.push(prefix.clone());
                prefix.pop();
            }
        }
    }
}

macro_rules! production_only {
    ($($method:ident: $ty:ident),* $(,)?) => {$(
        fn $method(&mut self, node: &'ast syn::$ty) {
            if !is_test_only(&node.attrs) {
                visit::$method(self, node);
            }
        }
    )*};
}

impl<'ast> Visit<'ast> for FamilyImports {
    production_only!(
        visit_file: File, visit_item_fn: ItemFn, visit_item_impl: ItemImpl,
        visit_impl_item_fn: ImplItemFn, visit_impl_item_const: ImplItemConst,
        visit_impl_item_type: ImplItemType, visit_trait_item_fn: TraitItemFn,
        visit_trait_item_const: TraitItemConst, visit_trait_item_type: TraitItemType,
        visit_expr_block: ExprBlock, visit_local: Local, visit_item_const: ItemConst,
        visit_item_static: ItemStatic, visit_item_type: ItemType, visit_item_macro: ItemMacro,
        visit_item_struct: ItemStruct, visit_item_enum: ItemEnum, visit_item_trait: ItemTrait,
        visit_expr_call: ExprCall, visit_expr_method_call: ExprMethodCall, visit_expr_if: ExprIf,
        visit_expr_path: ExprPath, visit_expr_struct: ExprStruct, visit_expr_macro: ExprMacro,
        visit_field: Field, visit_variant: Variant, visit_arm: Arm,
    );

    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if is_test_only(&node.attrs) {
            return;
        }
        let dir = self.directory.join(node.ident.to_string());
        let mut child = Self::new(dir.clone(), self.depth + 1, self.inside_models);
        if node.content.is_some() {
            visit::visit_item_mod(&mut child, node);
        } else {
            let override_path = node.attrs.iter().find_map(|attr| {
                if attr.path().is_ident("path")
                    && let Meta::NameValue(value) = &attr.meta
                    && let Expr::Lit(lit) = &value.value
                    && let syn::Lit::Str(name) = &lit.lit
                {
                    Some(self.path_attr_directory.join(name.value()))
                } else {
                    None
                }
            });
            let path = if let Some(path) = override_path {
                child.directory = path.parent().unwrap().to_owned();
                path
            } else {
                let sibling = dir.with_extension("rs");
                if sibling.is_file() {
                    sibling
                } else {
                    dir.join("mod.rs")
                }
            };
            child.path_attr_directory = path.parent().unwrap().to_owned();
            child.visit_file(&parse_source(&path));
        }
        self.targets.extend(child.finish());
    }

    fn visit_item_use(&mut self, node: &'ast syn::ItemUse) {
        if !is_test_only(&node.attrs) {
            self.import(&mut Vec::new(), &node.tree);
        }
    }

    fn visit_path(&mut self, path: &'ast syn::Path) {
        if path.segments.len() > 1 {
            let parts: Vec<_> = path.segments.iter().map(|s| s.ident.to_string()).collect();
            self.paths.push(parts);
        }
        visit::visit_path(self, path);
    }
}

const PRIVATE_FAMILY_EDGES: &[(&str, &str)] = &[];

fn concrete_model_families(root: &Path, models: &syn::File) -> BTreeSet<String> {
    // Family modules have dedicated roots. Legacy shared modules (including
    // ones with submodules) must not be mistaken for concrete families.
    models
        .items
        .iter()
        .filter_map(|item| {
            let syn::Item::Mod(module) = item else {
                return None;
            };
            let name = module.ident.to_string();
            (!is_test_only(&module.attrs)
                && root.join(&name).join("mod.rs").is_file()
                && !matches!(name.as_str(), "audio_frontend" | "fastconformer"))
            .then_some(name)
        })
        .collect()
}

#[test]
fn production_family_imports_do_not_gain_private_peers() {
    let root = models_root();
    let models = parse_source(&root.with_extension("rs"));
    let families = concrete_model_families(&root, &models);
    let mut actual = BTreeSet::new();
    for family in &families {
        let dir = root.join(family);
        let mut imports = FamilyImports::new(dir.clone(), 2, true);
        imports.visit_file(&parse_source(&dir.join("mod.rs")));
        let imports = imports.finish();
        assert!(
            !imports.contains("*"),
            "{family} must not glob-import models"
        );
        for target in &families {
            if family != target && imports.contains(target) {
                actual.insert((family.as_str(), target.as_str()));
            }
        }
    }
    assert_eq!(
        actual,
        PRIVATE_FAMILY_EDGES.iter().copied().collect(),
        "move cross-family dependencies to shared helpers"
    );
}

#[test]
fn production_shared_foundations_do_not_import_model_families() {
    let root = models_root();
    let src = root.parent().unwrap();
    let families = concrete_model_families(&root, &parse_source(&root.with_extension("rs")));
    let lib = parse_source(&src.join("lib.rs"));
    let mut violations = BTreeSet::new();

    // Check the production module trees, including their .rs entry points.
    // Registration/routing and auxiliary-model consumers are not foundations.
    for name in [
        "nn",
        "ggml_runtime",
        "device",
        "audio",
        "capacity",
        "installed_model_store",
        "content_store",
        "capability_pack",
        "model_store_gc",
        "pull",
    ] {
        let module = lib
            .items
            .iter()
            .find_map(|item| match item {
                Item::Mod(module) if module.ident == name && !is_test_only(&module.attrs) => {
                    Some(module)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing production module {name} in lib.rs"));
        let mut imports = FamilyImports::new(src.to_owned(), 0, false);
        imports.visit_item_mod(module);
        let imports = imports.finish();
        if imports.contains("*") {
            violations.insert(format!("{name} -> models::*"));
        }
        for family in imports.intersection(&families) {
            violations.insert(format!("{name} -> models::{family}"));
        }
    }

    assert!(
        violations.is_empty(),
        "shared foundations must not depend on concrete model families:\n{}",
        violations.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn production_import_gate_detects_private_paths_but_not_test_fixtures() {
    let file = syn::parse_file(
        r#"
        use self::peers::canary::Encoder;
        use crate::{models::{self as peers, qwen::Decoder as D}};
        use super::{whisper as w, fastconformer::Encoder};
        #[cfg(test)] use crate::models::fake::Fixture;
        #[cfg(test)] mod fixtures;
        #[cfg(test)] mod tests { use super::super::fake; }
        fn run() {
            #[cfg(test)] { crate::models::fake::run(); }
            peers::cohere::run();
        }
        mod nested { use super::super::mimo_asr; }
    "#,
    )
    .unwrap();
    let mut imports = FamilyImports::new(PathBuf::new(), 2, true);
    imports.visit_file(&file);
    let imports = imports.finish();
    assert_eq!(
        imports,
        [
            "canary",
            "cohere",
            "fastconformer",
            "mimo_asr",
            "qwen",
            "whisper"
        ]
        .map(String::from)
        .into()
    );
}

#[test]
fn foundation_import_gate_distinguishes_families_shared_modules_and_test_code() {
    let file = syn::parse_quote! {
        use crate::models;
        use crate::{models::{self as peers, native_execution_services::ExecutionLaneKey}};
        use super::models::{runtime_receipts::RuntimeReceiptCollector, firered_punc as punc};
        #[cfg(test)] use crate::models::sensevoice as fixture;
        #[cfg(test)] mod fixtures;
        #[cfg(test)] mod tests { use crate::models::sensevoice; }
        #[cfg(all(test, unix))]
        fn fixture() { crate::models::sensevoice::run(); }
        impl Fixtures {
            #[cfg(test)]
            const ENCODER: crate::models::sensevoice::Encoder = fixture();
        }
        #[cfg(any(test, unix))]
        fn live() {
            #[cfg(test)] { peers::sensevoice::run(); }
            peers::qwen::run();
            models::cohere::run();
        }
        mod whisper {}
        mod nested {
            use super::whisper; // A local sibling, not models::whisper.
            use super::super::models::pyannote;
        }
        use crate::models::*;
    };
    let root = models_root();
    let families = concrete_model_families(&root, &parse_source(&root.with_extension("rs")));
    let mut imports = FamilyImports::new(PathBuf::new(), 1, false);
    imports.visit_file(&file);
    let imports = imports.finish();
    assert!(imports.contains("*") && !imports.contains("sensevoice"));
    assert!(imports.contains("native_execution_services") && imports.contains("runtime_receipts"));
    assert_eq!(
        imports
            .intersection(&families)
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["cohere", "firered_punc", "pyannote", "qwen"]
    );
}

fn result_ok_type_name(output: &ReturnType) -> Option<String> {
    let ReturnType::Type(_, output) = output else {
        return None;
    };
    let Type::Path(result) = output.as_ref() else {
        return None;
    };
    let result = result.path.segments.last()?;
    if result.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(arguments) = &result.arguments else {
        return None;
    };
    let GenericArgument::Type(Type::Path(ok_type)) = arguments.args.first()? else {
        return None;
    };
    ok_type
        .path
        .segments
        .last()
        .map(|segment| segment.ident.to_string())
}

fn struct_carries_verified_pack(item: &syn::ItemStruct) -> bool {
    let Fields::Named(fields) = &item.fields else {
        return false;
    };
    fields.named.iter().any(|field| {
        field.ident.as_ref().is_some_and(|name| name == "verified_pack")
            && matches!(
                &field.ty,
                Type::Path(path)
                    if path.path.segments.last().is_some_and(|segment| segment.ident == "VerifiedPack")
            )
    })
}

#[test]
fn production_model_importers_cannot_call_the_raw_gguf_writer() {
    let root = models_root();
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    let mut violations = Vec::new();
    for path in files {
        let relative = path.strip_prefix(&root).unwrap_or(&path);
        if matches!(
            relative.to_str(),
            Some("oasr_metadata.rs" | "pack_verifier.rs" | "family_source_gates.rs")
        ) {
            continue;
        }
        let syntax = ProductionSyntax::collect(&path);
        if syntax.calls.contains("write_gguf_file_v0") {
            violations.push(relative.display().to_string());
        }
    }
    assert!(
        violations.is_empty(),
        "production model importers must use OasrPackWriter; raw GGUF calls found in: {}",
        violations.join(", ")
    );
}

#[test]
fn public_runtime_pack_imports_carry_the_writer_proof() {
    let root = models_root();
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    let mut checked = 0usize;
    let mut violations = Vec::new();

    for path in files {
        let file = parse_source(&path);
        let structs = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(item) if !is_test_only(&item.attrs) => {
                    Some((item.ident.to_string(), item))
                }
                _ => None,
            })
            .collect::<std::collections::BTreeMap<_, _>>();

        for function in file.items.iter().filter_map(|item| match item {
            Item::Fn(function) if !is_test_only(&function.attrs) => Some(function),
            _ => None,
        }) {
            let name = function.sig.ident.to_string();
            let is_public_pack_import = matches!(function.vis, Visibility::Public(_))
                && name.ends_with("_to_runtime_pack")
                && (name.starts_with("convert_local_") || name.starts_with("import_"));
            if !is_public_pack_import {
                continue;
            }
            checked += 1;
            let Some(ok_type) = result_ok_type_name(&function.sig.output) else {
                violations.push(format!(
                    "{}::{name} must return Result<VerifiedPack or a local result struct, _>",
                    path.strip_prefix(&root).unwrap_or(&path).display()
                ));
                continue;
            };
            if ok_type == "VerifiedPack" {
                continue;
            }
            if !structs
                .get(&ok_type)
                .is_some_and(|result| struct_carries_verified_pack(result))
            {
                violations.push(format!(
                    "{}::{name} returns {ok_type} without a named VerifiedPack field",
                    path.strip_prefix(&root).unwrap_or(&path).display()
                ));
            }
        }
    }

    assert!(
        checked > 0,
        "runtime-pack importer gate matched no functions"
    );
    assert!(
        violations.is_empty(),
        "public runtime-pack importers must return the writer's proof; output paths are diagnostic only:\n{}",
        violations.join("\n")
    );
}

#[test]
fn removed_family_architecture_apis_cannot_return() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    let forbidden = [
        "OpenAsrFamilyIntegrationDescriptor",
        "GgmlAsrRuntimeSourcePreflight",
        "FamilyDefinitionRegistry",
        "GgmlFamilyRegistry",
        "ggml_family_registry",
        "BUILTIN_COMPONENT_DESCRIPTORS",
        "_runtime_descriptor_v1",
        "materialize_builtin_executor_component",
        "frontend_component_registry",
        "runtime_tensor_contract_registry",
        "runtime_weight_component_registry",
        "runtime_asset_bootstrap",
        "runtime_component_bootstrap",
        "ggml_composed_executor",
        "ComposedGgmlAsrExecutor",
        "shared_decode_driver",
        "OpenAsrExecutorOwnership",
        "OpenAsrPreparedRuntimeEviction",
        "OpenAsrGraphReuse",
        "AcousticEncoderPrefixesV1",
        "QuantComponent",
        "supports_lora_adapter",
        "with_whisper_non_streaming_cpu",
        "WhisperDecoderLoopRunner",
        "WhisperTokenizerProvider",
        "WhisperDecoderGraphRunnerGgmlV0",
        "WhisperTokenizerProviderGgufV0",
        "GgmlAsrStreamingTranscriptDriverFactory",
        "GgmlAsrStreamingTranscriptExecutor",
        "MoonshineServeBatchConfigFromPolicy",
        "XasrSelfAttentionWeightExt",
        "FunasrNanoEncoderAdapterActorState",
        "FunasrNanoDecoderActorState",
        "FireRedLlmDecoderActorState",
        "MimoAsrPreparedRuntimeActorState",
        "GraniteSpeechPreparedRuntimeActorState",
        "NoPhraseBiasTokenSource",
        "CohereServeBatchConfigFromPolicy",
        "WhisperServeBatchConfigFromPolicy",
        "RuntimeBuildIdentitySource",
        "block_stack: None",
    ];
    let mut violations = Vec::new();
    for path in files {
        if path.ends_with("models/family_source_gates.rs") {
            continue;
        }
        let syntax = ProductionSyntax::collect(&path);
        for symbol in forbidden {
            let found = if symbol == "block_stack: None" {
                syntax.block_stack_none
            } else {
                path.file_stem().is_some_and(|stem| stem == symbol)
                    || syntax
                        .identifiers
                        .iter()
                        .any(|identifier| identifier == symbol || identifier.ends_with(symbol))
            };
            if found {
                violations.push(format!(
                    "{} contains {symbol}",
                    path.strip_prefix(&root).unwrap_or(&path).display()
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "obsolete model-family APIs are forbidden:\n{}",
        violations.join("\n")
    );
}

#[test]
fn retired_family_apis_cannot_return_to_agent_guidance() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("openasr-core lives under <repo>/crates");
    let policy = include_str!("retired_guidance.txt").replace("\r\n", "\n");
    let (guidance, forbidden) = policy
        .trim()
        .split_once("\n\n")
        .expect("expected paths and retired symbols separated by a blank line");
    let mut violations = Vec::new();
    for name in guidance.lines() {
        let path = repo_root.join(name);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        for symbol in forbidden.lines() {
            if source.contains(symbol) {
                violations.push(format!("{} contains {symbol}", path.display()));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "agent guidance must not teach retired model-family APIs:\n{}",
        violations.join("\n")
    );
}

#[test]
fn shared_prepared_runtime_registry_does_not_match_family_architecture_ids() {
    assert_production_does_not_reference(
        &models_root().join("runtime_prepared_registry.rs"),
        "_GGML_ARCHITECTURE_ID",
    );
}

#[test]
fn cohere_tokenizer_stays_in_the_family_module() {
    let path = models_root().join("tokenizer_component_registry.rs");
    for forbidden in ["CohereTranscribe", "COHERE_TRANSCRIBE", "cohere-transcribe"] {
        assert_production_does_not_reference(&path, forbidden);
    }
}

#[test]
fn production_family_policy_does_not_parse_backend_provider_names() {
    use crate::arch::OpenAsrArchitectureRegistry;

    let root = models_root();
    let src = root.parent().unwrap();
    let mut files = Vec::new();
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        rust_files_below(&root.join(descriptor.identity.module_slug), &mut files);
    }
    rust_files_below(&src.join("nn/causal_lm"), &mut files);
    let mut violations = Vec::new();
    for path in files {
        let syntax = ProductionSyntax::collect(&path);
        if syntax.parses_provider_names() {
            violations.push(format!(
                "{} parses {:?}",
                path.strip_prefix(src).unwrap_or(&path).display(),
                syntax.provider_name_parses
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "family policy must consume typed backend kinds/capabilities; raw provider-name parsing belongs in shared runtime code:\n{}",
        violations.join("\n")
    );
}

#[test]
fn native_backend_production_does_not_match_dolphin_architecture_directly() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/api/backend/native.rs");
    assert_production_does_not_reference(&path, "DOLPHIN_GGML_ARCHITECTURE_ID");
}

#[test]
fn qwen_shaped_families_quote_only_through_the_bound_decoder_contract() {
    let root = models_root();
    for (relative, required_call) in [
        (
            "funasr_nano/llm_transformer.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
        (
            "mimo_asr/llm_transformer.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
        (
            "firered_llm/llm_transformer.rs",
            "quoted_qwen_decoder_system_memory_bytes",
        ),
        (
            "moss_transcribe_diarize/prepared_runtime.rs",
            "add_qwen_decoder_prepared_runtime_quote",
        ),
    ] {
        let path = root.join(relative);
        let syntax = ProductionSyntax::collect(&path);
        assert!(
            syntax.calls_or_invokes_method(required_call),
            "{relative} must derive its decoder host quote from {required_call}"
        );
        for retired in [
            "quoted_retained_system_memory_bytes_for_family",
            "qwen_decoder_layer_tensor_descriptors",
            "qwen_decoder_tail_tensor_descriptors",
            "qwen_decoder_runtime_tensor_descriptors",
        ] {
            assert!(
                !syntax.references_identifier(retired),
                "{relative} must not reintroduce split Qwen decoder seam {retired}"
            );
        }
    }
}

#[test]
fn qwen_shaped_family_constructors_keep_the_bound_plan_tail_compile_chain() {
    let root = models_root();
    let nano = ProductionSyntax::collect(&root.join("funasr_nano/llm_transformer.rs"));
    assert!(
        nano.calls_or_invokes_method("funasr_nano_qwen_decoder_contract")
            && nano.calls_or_invokes_method("from_contract"),
        "FunASR must bind its decoder contract and pass it to the shared audio decoder"
    );
    for (relative, binder) in [
        (
            "../nn/causal_lm/audio_decoder.rs",
            "build_runtime_tensor_reader_from_preflight",
        ),
        (
            "mimo_asr/llm_transformer.rs",
            "mimo_asr_qwen_decoder_contract",
        ),
        (
            "firered_llm/llm_transformer.rs",
            "firered_llm_qwen_decoder_contract",
        ),
    ] {
        let syntax = ProductionSyntax::collect(&root.join(relative));
        for required in [
            binder,
            "for_qwen_family",
            "load_qwen_decoder_tail_from_contract",
        ] {
            assert!(
                syntax.calls_or_invokes_method(required),
                "{relative} must keep its production decoder on the bound contract chain; missing {required}"
            );
        }
        assert!(
            syntax.calls_or_invokes_method("compile_qwen_whole_decoder_graph_from_prepared_plan")
                || syntax.calls_or_invokes_method(
                    "compile_qwen_whole_decoder_graph_from_prepared_plan_with_native_gqa"
                ),
            "{relative} must materialize the prepared decoder through a shared compile seam"
        );
    }

    let moss_prepare = "moss_transcribe_diarize/prepared_runtime.rs";
    let syntax = ProductionSyntax::collect(&root.join(moss_prepare));
    for required in [
        "moss_td_qwen_decoder_contract",
        "for_qwen_family",
        "load_qwen_decoder_tail_from_contract",
    ] {
        assert!(
            syntax.calls_or_invokes_method(required),
            "{moss_prepare} must keep its production decoder on the bound contract chain; missing {required}"
        );
    }
    let moss_compile = "moss_transcribe_diarize/llm_decoder.rs";
    let moss_compile_syntax = ProductionSyntax::collect(&root.join(moss_compile));
    assert!(
        moss_compile_syntax
            .calls_or_invokes_method("compile_qwen_whole_decoder_graph_from_prepared_plan")
            || moss_compile_syntax.calls_or_invokes_method(
                "compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa"
            ),
        "{moss_compile} must materialize the prepared decoder through the shared compile seam"
    );
    assert!(
        moss_compile_syntax.references_identifier("QwenWholeDecoderPlan")
            && moss_compile_syntax.calls_or_invokes_method("layer_count"),
        "{moss_compile} must derive actor graph-handle quotes from the prepared decoder plan"
    );

    let moss_actor = "moss_transcribe_diarize/executor.rs";
    assert!(
        ProductionSyntax::collect(&root.join(moss_actor)).calls_with_borrowed_field(
            "quoted_resident_system_memory_bytes",
            "prepared",
            "decoder_plan",
        ),
        "{moss_actor} must pass the prepared decoder plan into the actor memory quote"
    );
}

#[test]
fn resident_model_actor_keys_exclude_request_capacity() {
    let root = models_root();
    for (relative, alias, expected) in [
        (
            "funasr_nano/executor.rs",
            "FunasrNanoDecoderRuntimeCacheKey",
            &["PackContentKey", "ExecutionLaneKey", "GgmlDecodeOutputPlan"][..],
        ),
        (
            "mimo_asr/executor.rs",
            "MimoAsrPreparedRuntimeCacheKey",
            &[
                "PackContentKey",
                "ExecutionLaneKey",
                "GgmlNativeGqaCapability",
                "GgmlDecodeOutputPlan",
            ][..],
        ),
        (
            "firered_llm/executor.rs",
            "FireRedLlmDecoderCacheKey",
            &[
                "PackContentKey",
                "ExecutionLaneKey",
                "GgmlNativeGqaCapability",
                "GgmlDecodeOutputPlan",
            ][..],
        ),
        (
            "moss_transcribe_diarize/executor.rs",
            "MossTdDecoderRuntimeCacheKey",
            &[
                "PackContentKey",
                "ExecutionLaneKey",
                "MossTdGraphRuntimeCacheProfile",
                "GgmlNativeGqaCapability",
                "GgmlDecodeOutputPlan",
            ][..],
        ),
        (
            "granite_speech/executor.rs",
            "GraniteSpeechPreparedRuntimeCacheKey",
            &[
                "PackContentKey",
                "ExecutionLaneKey",
                "DeviceGreedyStepOutputMode",
                "GgmlDecodeOutputPlan",
            ][..],
        ),
        (
            "sensevoice/executor.rs",
            "SenseVoiceRuntimeCacheKey",
            &[
                "PackContentKey",
                "ExecutionLaneKey",
                "GgmlDecodeOutputContract",
                "GgmlDecodeOutputPlan",
                "GgmlDecodeReuseMode",
            ][..],
        ),
        (
            "qwen/ggml_executor.rs",
            "Qwen3AsrDecoderRuntimeCacheKey",
            &[
                "PackContentKey",
                "ExecutionLaneKey",
                "String",
                "GgmlNativeGqaCapability",
                "QwenQkvExecutionMode",
                "GgmlDecodeOutputPlan",
                // Fresh and reusable graphs must never share a resident owner.
                "GgmlDecodeReuseMode",
            ][..],
        ),
    ] {
        assert_tuple_alias_components(&root.join(relative), alias, expected);
    }
}

#[test]
fn families_without_output_plan_keys_keep_plan_invariant_topology() {
    let root = models_root();
    // Whisper retained decoder/unified graphs always emit complete logits.
    // Compact vs full-logits is not a topology split, so the owner key must
    // not grow a mechanical GgmlDecodeOutputPlan component.
    assert_tuple_alias_components(
        &root.join("whisper/ggml_executor.rs"),
        "WhisperDecoderPersistentSessionKey",
        &[
            "PackContentKey",
            "StrongFileIdentity",
            "ExecutionLaneKey",
            "Seq2SeqResidentCapacity",
            "WhisperLoadedF16WeightMode",
        ],
    );
    assert_tuple_alias_components(
        &root.join("whisper/ggml_executor.rs"),
        "WhisperUnifiedPersistentSessionKey",
        &[
            "PackContentKey",
            "StrongFileIdentity",
            "ExecutionLaneKey",
            "Seq2SeqResidentCapacity",
            "WhisperLoadedF16WeightMode",
        ],
    );
    assert_tuple_alias_components(
        &root.join("dolphin/executor.rs"),
        "DolphinPreparedRuntimeCacheKey",
        &["PackContentKey", "ExecutionLaneKey"],
    );
    assert_tuple_alias_components(
        &root.join("wav2vec2_ctc/executor.rs"),
        "Wav2Vec2RuntimeCacheKey",
        &["PackContentKey", "ExecutionLaneKey"],
    );

    let forbidden = [
        "GgmlDecodeOutputPlan",
        "DeviceGreedyStepOutputMode",
        "NativeFirstMaxToken",
        "DeviceTop1",
    ];
    for relative in [
        "whisper/ggml_executor.rs",
        "whisper/ggml_decoder_graph.rs",
        "whisper/batched_decode.rs",
        "dolphin/executor.rs",
        "wav2vec2_ctc/executor.rs",
        "parakeet_tdt/executor.rs",
        "nemotron_streaming/executor.rs",
    ] {
        let syntax = ProductionSyntax::collect(&root.join(relative));
        for ident in forbidden {
            assert!(
                !syntax.references_identifier(ident),
                "{relative} topology is plan-invariant and must not reference {ident}"
            );
        }
    }
}

#[test]
fn sensevoice_production_uses_complete_frame_logits_and_resolved_cache_identity() {
    let root = models_root().join("sensevoice");
    let encoder = std::fs::read_to_string(root.join("encoder_graph.rs"))
        .expect("read SenseVoice encoder graph");
    assert!(
        encoder.contains("compute_output_f32_rows_with_evidence(logits, vocab_size, frames)"),
        "SenseVoice production must read back complete frame logits",
    );
    for forbidden in ["FrameTokenIds", "top1_argmax_first_max", "device_greedy"] {
        assert!(
            !encoder.contains(forbidden),
            "SenseVoice encoder must not authorize compact output through '{forbidden}'",
        );
    }

    let executor =
        std::fs::read_to_string(root.join("executor.rs")).expect("read SenseVoice executor");
    for required in [
        "resolved_runtime.output_contract()",
        "resolved_runtime.output_plan()",
        "resolved_runtime.reuse_mode()",
        "GgmlDecodeOutputPlan",
        "GgmlDecodeReuseMode",
    ] {
        assert!(
            executor.contains(required),
            "SenseVoice runtime must consume immutable resolved {required}",
        );
    }
    for forbidden in [
        "FrameTokenIds",
        "encode_lfr_with_prompt_frame_token_ids",
        "device_greedy_step_output_mode",
        "DeviceGreedyStepOutputMode",
    ] {
        assert!(
            !executor.contains(forbidden),
            "SenseVoice executor must not restore compact output path '{forbidden}'",
        );
    }
}

#[test]
fn granite_token_embeddings_stay_mapped_and_family_local() {
    let root = models_root();
    let granite_root = root.join("granite_speech");
    assert!(
        !granite_root.join("runtime_provider.rs").exists(),
        "Granite must not restore the shallow host-f32 runtime provider",
    );

    let executor =
        std::fs::read_to_string(granite_root.join("executor.rs")).expect("read Granite executor");
    assert!(
        executor.contains("load_mapped_token_embedding_table_from_reader")
            && executor.contains("MappedTokenEmbeddingTable"),
        "Granite production must own the shared mmap-backed token-row gatherer",
    );
    assert!(
        executor.contains("device_greedy_step_output_mode_for_resolved_runtime"),
        "Granite must consume the shared planner instead of a provider compact allowlist",
    );
    assert!(
        !executor.contains("device_greedy_step_output_mode("),
        "Granite must not restore the pre-planner Cuda/Vulkan compact shim",
    );
    for forbidden in [
        "GraniteSpeechDecoderWeightProvider",
        "load_tensors_from_preflight",
        "host_tensor_f32_copy_dequantized_by_name",
    ] {
        assert!(
            !executor.contains(forbidden),
            "Granite executor must not restore shallow/full-f32 seam '{forbidden}'",
        );
    }

    let decode_executor = std::fs::read_to_string(granite_root.join("decode_executor.rs"))
        .expect("read Granite decode executor");
    assert!(
        decode_executor.contains("decode_step_from_embedding")
            && decode_executor.contains("gather_rows(&[new_token])"),
        "Granite incremental decode must materialize exactly one mapped token row per step",
    );
}

#[test]
fn file_transcription_uses_explicit_inventory_policies() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // Scope this to file dispatch, not native.rs's content-bound Granite
    // compatibility shim or streaming session setup.
    let dispatch = ProductionSyntax::collect(&root.join("api/backend/native_transcribe.rs"));
    let overrides = dispatch.file_architecture_overrides();
    assert!(
        overrides.is_empty(),
        "file ASR policy must come from the descriptor: {overrides:?}"
    );
    let inventory = ProductionSyntax::collect(&root.join("arch/mod.rs"));
    assert!(
        inventory.descriptor_updates.is_empty(),
        "declare family policy fields explicitly: {:?}",
        inventory.descriptor_updates
    );
}

#[test]
fn file_policy_gate_distinguishes_production_dispatch_from_fixtures() {
    let mut syntax = ProductionSyntax::default();
    syntax.visit_file(&syn::parse_quote! {
        fn dispatch(model_architecture: &str, provider_name: &str) {
            if model_architecture == crate::arch::COHERE_V2_GGML_ARCHITECTURE_ID {}
            if "whisper" != family.model_architecture {}
            match model_architecture { "a" | "b" => true, "c" => false, _ => false };
            if provider_name == "CUDA" {}
            let _ = OpenAsrExecutionContract { phrase_bias: strategy, ..base.execution_contract };
        }
    });
    assert_eq!(
        syntax.file_architecture_overrides(),
        BTreeSet::from(["COHERE_V2_GGML_ARCHITECTURE_ID", "whisper", "a", "b", "c"])
    );
    assert!(syntax.parses_provider_names());
    assert!(
        syntax
            .descriptor_updates
            .contains("OpenAsrExecutionContract")
    );

    let mut clean = ProductionSyntax::default();
    clean.visit_file(&syn::parse_quote! {
        #[cfg(test)]
        const FAMILY: &str = WHISPER_GGML_ARCHITECTURE_ID;
        #[cfg(test)]
        static ROW: OpenAsrArchitectureDescriptor = OpenAsrArchitectureDescriptor { ..base };
        fn dispatch() {
            resolve_auxiliary_execution_plan(services, crate::models::qwen::QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID, intent);
            if family.model_architecture == selected.model_architecture {}
            if lane.provider() == ExecutionProvider::Cuda {}
            let _ = LongFormOptions { mode, ..defaults };
        }
        #[cfg(test)]
        mod tests {
            fn fixture() {
                if model_architecture == WHISPER_GGML_ARCHITECTURE_ID {}
                if backend_name == "cuda" {}
                let _ = OpenAsrArchitectureDescriptor { ..base };
            }
        }
    });
    assert!(clean.file_architecture_overrides().is_empty());
    assert!(!clean.parses_provider_names());
    assert!(clean.descriptor_updates.is_empty());
}

#[test]
fn shared_decode_topologies_call_their_declared_driver() {
    use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrDecodeDriverStrategy};

    let root = models_root();
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        let (required_call, requires_truncation_forwarding) =
            match descriptor.topology_contract.decode_driver {
                OpenAsrDecodeDriverStrategy::SharedSeq2SeqGreedy { .. } => {
                    ("run_builtin_seq2seq_decode_policy", true)
                }
                OpenAsrDecodeDriverStrategy::SharedCtcGreedy { .. } => {
                    ("run_builtin_ctc_decode_policy", false)
                }
                OpenAsrDecodeDriverStrategy::Dedicated { .. } => continue,
            };

        let family_root = root.join(descriptor.identity.module_slug);
        let mut files = Vec::new();
        rust_files_below(&family_root, &mut files);
        let mut calls = BTreeSet::new();
        let mut methods = BTreeSet::new();
        for path in files {
            let syntax = ProductionSyntax::collect(&path);
            calls.extend(syntax.calls);
            methods.extend(syntax.methods);
        }

        assert!(
            calls.contains(required_call),
            "inventory family '{}' declares {:?} but its production AST never calls {required_call}",
            descriptor.identity.model_family,
            descriptor.topology_contract.decode_driver,
        );
        if requires_truncation_forwarding {
            assert!(
                methods.contains("into_decode_truncation"),
                "inventory family '{}' uses the shared seq2seq driver but never forwards its stop reason",
                descriptor.identity.model_family,
            );
        }
    }
}

#[test]
fn decode_drivers_forward_request_scoped_work_progress() {
    use crate::arch::{OpenAsrArchitectureRegistry, OpenAsrDecodeDriverStrategy};

    let root = models_root();
    for descriptor in OpenAsrArchitectureRegistry::with_builtins().descriptors() {
        if matches!(
            descriptor.topology_contract.decode_driver,
            OpenAsrDecodeDriverStrategy::Dedicated { .. }
        ) {
            continue;
        }

        let family_root = root.join(descriptor.identity.module_slug);
        let mut files = Vec::new();
        rust_files_below(&family_root, &mut files);
        assert!(
            files.iter().any(|path| {
                ProductionSyntax::collect(path)
                    .calls_or_invokes_method("decode_work_progress_observer")
            }),
            "inventory family '{}' must forward the request-scoped decode work observer into its shared driver",
            descriptor.identity.model_family,
        );
    }

    for module_slug in [
        "dolphin",
        "nemotron_streaming",
        "parakeet_tdt",
        "xasr_zipformer",
    ] {
        let family_root = root.join(module_slug);
        let mut files = Vec::new();
        rust_files_below(&family_root, &mut files);
        assert!(
            files.iter().any(|path| {
                ProductionSyntax::collect(path)
                    .calls_or_invokes_method("decode_work_progress_observer")
            }),
            "dedicated decode family '{module_slug}' must forward the request-scoped decode work observer into its natural work loop",
        );
    }

    let seq2seq_source = std::fs::read_to_string(root.join("seq2seq_greedy_decode.rs"))
        .expect("read shared seq2seq driver");
    assert!(
        !seq2seq_source.contains("thread_local!") && !seq2seq_source.contains("TokenStepProgress"),
        "shared decode progress must travel with the request, never caller-thread TLS",
    );
}

#[test]
fn evidence_gate_checks_each_generic_step_impl_and_excludes_test_fixtures() {
    let file: syn::File = syn::parse_quote! {
        impl<M> crate::Seq2SeqGreedyDecodeStepExecutor for First<M> {
            fn take_compute_evidence(&mut self) {}
        }
        impl Seq2SeqGreedyDecodeStepExecutor for Second {
            #[cfg(test)]
            fn take_compute_evidence(&mut self) {}
        }
        #[cfg(test)]
        mod fixtures {
            impl Seq2SeqGreedyDecodeStepExecutor for TestOnly {}
        }
    };
    let mut syntax = ProductionSyntax::default();
    syntax.visit_file(&file);
    assert_eq!(syntax.seq2seq_step_evidence, [true, false]);
}

#[test]
fn production_seq2seq_step_executors_mint_compute_evidence() {
    let root = models_root();
    let mut files = Vec::new();
    rust_files_below(&root, &mut files);
    for path in files {
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        if !source.contains("Seq2SeqGreedyDecodeStepExecutor") {
            continue;
        }
        let evidence = ProductionSyntax::collect(&path).seq2seq_step_evidence;
        if evidence.is_empty() {
            continue;
        }
        assert!(
            evidence.into_iter().all(|minted| minted),
            "{} implements Seq2SeqGreedyDecodeStepExecutor without take_compute_evidence; GPU receipts fail closed without a minted selection witness",
            path.display()
        );
        for (line_no, line) in source.lines().enumerate() {
            if line.contains("compute_outputs_into_f32(")
                && !line.contains("compute_outputs_into_f32_with_evidence")
            {
                panic!(
                    "{}:{} discards compute evidence via compute_outputs_into_f32; seq2seq token steps must use compute_outputs_into_f32_with_evidence or compute_greedy_step_output_with_evidence",
                    path.display(),
                    line_no + 1
                );
            }
        }
    }
    let granite_session = root.join("granite_speech/decode_session.rs");
    let granite_source = std::fs::read_to_string(&granite_session)
        .unwrap_or_else(|error| panic!("read {}: {error}", granite_session.display()));
    assert!(
        granite_source.contains("compute_outputs_into_f32_with_evidence")
            && granite_source.contains("compute_greedy_step_output_with_evidence"),
        "granite growing-KV and reuse decode paths must both mint a compute witness"
    );
    for (line_no, line) in granite_source.lines().enumerate() {
        if line.contains("compute_outputs_into_f32(")
            && !line.contains("compute_outputs_into_f32_with_evidence")
        {
            panic!(
                "{}:{} growing-KV logits readback drops compute evidence",
                granite_session.display(),
                line_no + 1
            );
        }
    }
}

#[test]
fn auxiliary_progress_is_explicit_and_request_scoped() {
    let source_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/diarize");
    for relative in ["segment/mod.rs", "external.rs", "voice_id/identity.rs"] {
        let path = source_root.join(relative);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        assert!(
            source.contains("WorkProgressObserver"),
            "{} must carry the shared request-local work observer explicitly",
            path.display(),
        );
        for forbidden in [
            "thread_local!",
            "ProgressGuard",
            "install_window_progress_sink",
            "install_embedding_progress_sink",
            "install_identity_batch_progress_sink",
        ] {
            assert!(
                !source.contains(forbidden),
                "{} must not restore auxiliary progress side channel '{forbidden}'",
                path.display(),
            );
        }
    }
}
