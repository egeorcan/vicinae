#pragma once
#include <QCoreApplication>
#include "builtins/calculator/calc-history-view-host.hpp"
#include "services/calculator-service/abstract-calculator-backend.hpp"
#include "services/calculator-service/calculator-service.hpp"
#include "services/calculator-service/currencies.hpp"
#include "command/command-database.hpp"
#include "ui/image/url.hpp"
#include "command/preference-schema.hpp"
#include "command/typed-command.hpp"
#include "services/toast/toast-service.hpp"
#include "service-registry.hpp"
#include "command/single-view-command-context.hpp"
#include "vicinae.hpp"
#include <qfuturewatcher.h>

class CalculatorHistoryCommand : public BuiltinViewCommand<CalcHistoryViewHost> {
  Q_DECLARE_TR_FUNCTIONS(CalculatorHistoryCommand)
  QString id() const override { return "history"; }
  QString name() const override { return tr("Calculator history"); }
  QString description() const override {
    return tr("Browse past calculations. You need to copy the result of a calculation for it to be saved "
              "in history.");
  }
  ImageURL iconUrl() const override {
    return ImageURL::builtin(BuiltinIcon::PlusMinusDivideMultiply).setBackgroundTint(SemanticColor::Blue);
  }
};

class CalculatorRefreshRatesCommand : public BuiltinCallbackCommand {
  Q_DECLARE_TR_FUNCTIONS(CalculatorRefreshRatesCommand)
  QString id() const override { return "refresh-rates"; }
  QString name() const override { return tr("Refresh Exchange Rates"); }
  QString description() const override {
    return tr("Refresh exchange rates used by the calculator to provide currency conversion features. Not "
              "all backends may support currency conversions or manually refreshing the rates.");
  }

  ImageURL iconUrl() const override {
    return ImageURL::builtin(BuiltinIcon::Globe01).setBackgroundTint(SemanticColor::Blue);
  }

  void execute(CommandController &ctrl) const override {
    using Watcher = QFutureWatcher<std::optional<std::string>>;

    auto calc = ctrl.context()->services->calculatorService();
    auto toast = ctrl.context()->services->toastService();
    auto task = calc->backend()->refreshExchangeRates();
    auto watcher = new QFutureWatcher<AbstractCalculatorBackend::RefreshExchangeRatesResult>;

    if (!calc->backend()->supportsRefreshExchangeRates()) {
      return toast->failure(tr("%1 can't refresh rates").arg(calc->backend()->displayName()));
    }

    ctrl.context()->navigation->clearSearchText();
    toast->dynamic(tr("Refreshing rates..."));
    watcher->setFuture(task);

    QObject::connect(watcher, &Watcher::finished, [watcher, toast]() {
      watcher->deleteLater();
      if (!watcher->isFinished()) return;
      if (auto result = watcher->result(); !result) {
        return toast->failure(QString::fromStdString(result.error()));
      }
      return toast->success(tr("Rates successfully refreshed"));
    });
  }
};

struct CalculatorPreferences {
  static constexpr std::string_view SYSTEM_CURRENCY = "system";

  std::string backend = "numen";
  std::string targetCurrency{SYSTEM_CURRENCY};
};

template <> struct PreferenceSchema<CalculatorPreferences> {
  Q_DECLARE_TR_FUNCTIONS(CalculatorPreferences)
public:
  PreferenceMeta backend{
      .title = tr("Calculator Backend"),
      .description = tr("Which backend to use to perform calculations"),
      .options =
          [] {
            std::vector<Preference::DropdownData::Option> options;
            for (const auto &backend : ServiceRegistry::instance()->calculatorService()->backends()) {
              options.emplace_back(Preference::DropdownData::Option{backend->displayName(), backend->id()});
            }
            return options;
          },
  };
  PreferenceMeta targetCurrency{
      .title = tr("Target currency"),
      .description = tr("Amounts such as \"50 usd\" are automatically converted to this currency. "
                        "Only supported by the Numen backend."),
      .options =
          [] {
            std::vector<Preference::DropdownData::Option> options;
            options.reserve(currency::CURRENCIES.size() + 1);
            options.emplace_back(Preference::DropdownData::Option{
                tr("System region"), QString::fromUtf8(CalculatorPreferences::SYSTEM_CURRENCY)});
            for (const auto &[code, name] : currency::CURRENCIES) {
              const auto id = QString::fromUtf8(code);
              options.emplace_back(Preference::DropdownData::Option{
                  QStringLiteral("%1 (%2)").arg(QCoreApplication::translate("Currency", name), id.toUpper()),
                  id});
            }
            return options;
          },
  };
};

class CalculatorExtension : public TypedCommandRepository<CalculatorPreferences> {
  Q_DECLARE_TR_FUNCTIONS(CalculatorExtension)

public:
  QString id() const override { return "calculator"; }
  QString displayName() const override { return tr("Calculator"); }
  QString description() const override {
    return tr("Do maths, convert units or search past calculations...");
  }
  ImageURL iconUrl() const override {
    return ImageURL::builtin(BuiltinIcon::PlusMinusDivideMultiply).setBackgroundTint(SemanticColor::Blue);
  }

  CalculatorExtension() {
    registerCommand<CalculatorHistoryCommand>();
    registerCommand<CalculatorRefreshRatesCommand>();
  }

  void preferencesChanged(const CalculatorPreferences &preferences) const override {
    auto calc = ServiceRegistry::instance()->calculatorService();

    calc->setTargetCurrency(preferences.targetCurrency == CalculatorPreferences::SYSTEM_CURRENCY
                                ? std::nullopt
                                : std::optional{preferences.targetCurrency});

    // make sure we always have a backend running
    if (!calc->setBackend(QString::fromStdString(preferences.backend)) && !calc->backend()) {
      calc->startFirstHealthy();
    }
  }
};
